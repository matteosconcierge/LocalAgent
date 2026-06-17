import Foundation

/// Unified tool-output truncation with file-save fallback.
///
/// When tool output exceeds the byte or line limit, the full text is saved to
/// a temp directory and the model receives a preview (head or tail) plus a
/// hint pointing to the saved file.  The model can then use `read_file` with
/// offset/limit to inspect specific sections.
///
/// Mirrors OpenCode's `Truncate.Service` (`truncate.ts`).
enum TruncationService {

    // MARK: - Configuration

    static let maxBytes = 50 * 1024          // 50 KB
    static let maxLines = 2_000
    static let truncationDir = NSTemporaryDirectory() + "localagent-tool-output/"

    // MARK: - Public

    /// Result of a truncation pass.
    enum Result {
        /// Output fits within limits — returned unchanged.
        case intact(String)
        /// Output was truncated.  `preview` is the head/tail slice to send to
        /// the model; `outputPath` is where the full text was saved.
        case truncated(preview: String, outputPath: String)
    }

    /// Truncate `text` if it exceeds the configured limits.
    /// When truncated, the full text is written to a file and a preview +
    /// hint is returned.
    static func process(_ text: String, direction: Direction = .head) -> Result {
        let data = Data(text.utf8)
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)

        if data.count <= maxBytes && lines.count <= maxLines {
            return .intact(text)
        }

        cleanupOldFiles()

        // Save the full output to a temp file.
        guard let outputPath = writeToFile(text) else {
            return .truncated(
                preview: buildPreview(text, direction: direction, outputPath: nil),
                outputPath: ""
            )
        }

        // Build the preview.
        return .truncated(
            preview: buildPreview(text, direction: direction, outputPath: outputPath),
            outputPath: outputPath
        )
    }

    /// Convenience: returns the text to embed in the tool result.
    /// If the output was not truncated, returns the original text.
    /// If truncated, returns the preview + hint.
    static func truncate(_ text: String, direction: Direction = .head) -> (text: String, truncated: Bool, outputPath: String?) {
        switch process(text, direction: direction) {
        case .intact(let text):
            return (text, false, nil)
        case .truncated(let preview, let path):
            return (preview, true, path.isEmpty ? nil : path)
        }
    }

    /// Truncate a JSON tool payload while preserving a valid JSON response shape.
    /// Scalar metadata from the original payload is kept; large arrays/objects are
    /// left in the saved full output and replaced with a preview + path.
    static func truncateJSONPayload(_ payload: [String: Any], direction: Direction = .head) -> (text: String, truncated: Bool, outputPath: String?) {
        let json = jsonString(payload)
        let processed = process(json, direction: direction)
        switch processed {
        case .intact(let text):
            return (text, false, nil)
        case .truncated(let preview, let path):
            var compact: [String: Any] = [:]
            for (key, value) in payload {
                if isScalarJSONValue(value) {
                    compact[key] = value
                }
            }
            compact["tool_output_truncated"] = true
            compact["truncated"] = true
            compact["preview"] = preview
            if !path.isEmpty {
                compact["full_output_path"] = path
                compact["message"] = "Full output saved. Use read_file with offset and limit to inspect specific sections."
            } else {
                compact["message"] = "Output was truncated, but LocalAgent could not save the full output to a temporary file."
            }
            return (jsonString(compact), true, path.isEmpty ? nil : path)
        }
    }

    // MARK: - Cleanup

    /// Remove files older than 7 days.  Call periodically (e.g. at app launch).
    static func cleanupOldFiles() {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: truncationDir) else { return }
        let cutoff = Date().addingTimeInterval(-7 * 24 * 3600)
        for entry in entries where entry.hasPrefix("tool_") {
            let path = truncationDir + entry
            let attrs = try? fm.attributesOfItem(atPath: path)
            if let mtime = attrs?[.modificationDate] as? Date, mtime < cutoff {
                try? fm.removeItem(atPath: path)
            }
        }
    }

    // MARK: - Private

    enum Direction {
        case head
        case tail
    }

    private static func writeToFile(_ text: String) -> String? {
        let fm = FileManager.default
        do {
            try fm.createDirectory(atPath: truncationDir, withIntermediateDirectories: true)
        } catch {
            return nil
        }
        let filename = "tool_\(Int(Date().timeIntervalSince1970 * 1000))_\(UUID().uuidString.prefix(8)).txt"
        let path = truncationDir + filename
        do {
            try text.write(toFile: path, atomically: true, encoding: .utf8)
        } catch {
            return nil
        }
        return path
    }

    private static func buildPreview(_ text: String, direction: Direction, outputPath: String?) -> String {
        let data = Data(text.utf8)
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        var hitBytes = false
        let preview: String

        switch direction {
        case .head:
            var out: [String] = []
            var bytes = 0
            for line in lines {
                let lineBytes = Data(line.utf8).count + (out.isEmpty ? 0 : 1)
                if out.count >= maxLines { break }
                if bytes + lineBytes > maxBytes {
                    hitBytes = true
                    if out.isEmpty {
                        out.append(clipUTF8(String(line), maxBytes: maxBytes, fromEnd: false))
                    }
                    break
                }
                out.append(String(line))
                bytes += lineBytes
            }
            if !hitBytes { hitBytes = bytes >= maxBytes || (out.count < lines.count && out.count < maxLines) }
            preview = out.joined(separator: "\n")

        case .tail:
            var out: [String] = []
            var bytes = 0
            for line in lines.reversed() {
                let lineBytes = Data(line.utf8).count + (out.isEmpty ? 0 : 1)
                if out.count >= maxLines { break }
                if bytes + lineBytes > maxBytes {
                    hitBytes = true
                    if out.isEmpty {
                        out.insert(clipUTF8(String(line), maxBytes: maxBytes, fromEnd: true), at: 0)
                    }
                    break
                }
                out.insert(String(line), at: 0)
                bytes += lineBytes
            }
            if !hitBytes { hitBytes = bytes >= maxBytes || (out.count < lines.count && out.count < maxLines) }
            preview = out.joined(separator: "\n")
        }

        let removed: String
        if hitBytes {
            removed = "\(max(0, data.count - Data(preview.utf8).count)) bytes"
        } else {
            removed = "\(max(0, lines.count - preview.split(separator: "\n", omittingEmptySubsequences: false).count)) lines"
        }

        let hint: String
        if let outputPath {
            hint = "Full output saved to: \(outputPath)\nUse read_file with offset/limit to view specific sections."
        } else {
            hint = "Full output could not be saved to a temporary file."
        }

        switch direction {
        case .head:
            return "\(preview)\n\n...\(removed) truncated...\n\n\(hint)"
        case .tail:
            return "...\(removed) truncated...\n\n\(hint)\n\n\(preview)"
        }
    }

    private static func clipUTF8(_ text: String, maxBytes: Int, fromEnd: Bool) -> String {
        let bytes = Array(text.utf8)
        guard bytes.count > maxBytes else { return text }
        guard maxBytes > 0 else { return "" }

        if fromEnd {
            var start = max(0, bytes.count - maxBytes)
            while start < bytes.count {
                if let clipped = String(bytes: bytes[start..<bytes.count], encoding: .utf8) {
                    return clipped
                }
                start += 1
            }
        } else {
            var end = min(maxBytes, bytes.count)
            while end > 0 {
                if let clipped = String(bytes: bytes[0..<end], encoding: .utf8) {
                    return clipped
                }
                end -= 1
            }
        }
        return ""
    }

    private static func isScalarJSONValue(_ value: Any) -> Bool {
        switch value {
        case is String, is NSNumber, is NSNull:
            return true
        default:
            return false
        }
    }

    private static func jsonString(_ dict: [String: Any]) -> String {
        if let data = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys]),
           let str = String(data: data, encoding: .utf8) {
            return str
        }
        return "{\"error\":\"failed to encode response\"}"
    }
}
