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

        // Save the full output to a temp file.
        let outputPath = writeToFile(text)

        // Build the preview.
        var hitBytes = false
        var preview = ""

        switch direction {
        case .head:
            var out: [String] = []
            var bytes = 0
            for line in lines {
                let lineBytes = Data(line.utf8).count + (out.isEmpty ? 0 : 1)
                if out.count >= maxLines { break }
                if bytes + lineBytes > maxBytes { hitBytes = true; break }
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
                if bytes + lineBytes > maxBytes { hitBytes = true; break }
                out.insert(String(line), at: 0)
                bytes += lineBytes
            }
            if !hitBytes { hitBytes = bytes >= maxBytes || (out.count < lines.count && out.count < maxLines) }
            preview = out.joined(separator: "\n")
        }

        let removed: String
        if hitBytes {
            removed = "\(data.count - Data(preview.utf8).count) bytes"
        } else {
            removed = "\(lines.count - preview.split(separator: "\n", omittingEmptySubsequences: false).count) lines"
        }

        let hint = "Full output saved to: \(outputPath)\nUse read_file with offset/limit to view specific sections, or grep to search the file."

        let formatted: String
        switch direction {
        case .head:
            formatted = "\(preview)\n\n...\(removed) truncated...\n\n\(hint)"
        case .tail:
            formatted = "...\(removed) truncated...\n\n\(hint)\n\n\(preview)"
        }

        return .truncated(preview: formatted, outputPath: outputPath)
    }

    /// Convenience: returns the text to embed in the tool result.
    /// If the output was not truncated, returns the original text.
    /// If truncated, returns the preview + hint.
    static func truncate(_ text: String, direction: Direction = .head) -> (text: String, truncated: Bool, outputPath: String?) {
        switch process(text, direction: direction) {
        case .intact(let text):
            return (text, false, nil)
        case .truncated(let preview, let path):
            return (preview, true, path)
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

    private static func writeToFile(_ text: String) -> String {
        let fm = FileManager.default
        try? fm.createDirectory(atPath: truncationDir, withIntermediateDirectories: true)
        let filename = "tool_\(Int(Date().timeIntervalSince1970 * 1000))_\(UUID().uuidString.prefix(8)).txt"
        let path = truncationDir + filename
        try? text.write(toFile: path, atomically: true, encoding: .utf8)
        return path
    }
}
