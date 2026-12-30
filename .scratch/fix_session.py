from pathlib import Path
us = chr(0x2581)
parts = []
parts.append("    List<AsrWord> TokensToWords(List<AsrToken> toks, int frameBase)\n")
parts.append("    {\n")
parts.append("        var words = new List<AsrWord>();\n")
parts.append("        var buf = new System.Text.StringBuilder();\n")
parts.append("        float start = -1, end = -1;\n")
parts.append("        void Flush()\n")
parts.append("        {\n")
parts.append("            if (buf.Length == 0) return;\n")
parts.append("            words.Add(new AsrWord { Text = buf.ToString(), Start = start, End = end });\n")
parts.append("            buf.Clear();\n")
parts.append("            start = -1;\n")
parts.append("        }\n")
parts.append("        foreach (AsrToken tok in toks)\n")
parts.append("        {\n")
parts.append("            if (tok.Id == 0 || tok.Id >= (uint)_model.Pieces.Count) continue;\n")
parts.append("            string piece = _model.Pieces[(int)tok.Id];\n")
parts.append("            if (piece.Length >= 2 && piece[0] == '<' && piece[^1] == '>') continue;\n")
parts.append("            float t0 = (frameBase + tok.Frame) * Fr / (float)Sr;\n")
parts.append("            float t1 = t0 + Fr / (float)Sr;\n")
parts.append("            if (piece.Length > 0 && piece[0] == '" + us + "')\n")
parts.append("            {\n")
parts.append("                Flush();\n")
parts.append("                buf.Append(piece.AsSpan(1));\n")
parts.append("                start = t0;\n")
parts.append("                end = t1;\n")
parts.append("            }\n")
parts.append("            else if (LangUsesChar())\n")
parts.append("            {\n")
parts.append("                Flush();\n")
parts.append("                buf.Append(piece);\n")
parts.append("                start = t0;\n")
parts.append("                end = t1;\n")
parts.append("                Flush();\n")
parts.append("            }\n")
parts.append("            else\n")
parts.append("            {\n")
parts.append("                if (start < 0) start = t0;\n")
parts.append("                buf.Append(piece);\n")
parts.append("                end = t1;\n")
parts.append("            }\n")
parts.append("        }\n")
parts.append("        Flush();\n")
parts.append("        return words;\n")
parts.append("    }\n")
method = "".join(parts)
p = Path("/workspace/TinyASR.NET/src/TinyAsr/Model/AsrSession.cs")
t = p.read_text()
idx = t.index("    List<AsrWord> TokensToWords")
i = t.index("{", idx)
depth = 0
j = i
while j < len(t):
    if t[j] == "{":
        depth += 1
    elif t[j] == "}":
        depth -= 1
        if depth == 0:
            j += 1
            break
    j += 1
p.write_text(t[:idx] + method + t[j:])
print('done')
