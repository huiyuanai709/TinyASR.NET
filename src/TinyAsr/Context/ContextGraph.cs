using TinyAsr.Model;
namespace TinyAsr.Context;

/// <summary>Shallow-fusion Aho-Corasick context biasing over BPE ids (tinyasr ContextGraph).</summary>
public sealed partial class ContextGraph
{
    public const float DefaultScore = 1.3f;
    const int MaxPhrases = 32;
    const uint EouToken = 12;

    readonly Node[] _nodes;
    readonly ushort[] _root;

    ContextGraph(Node[] nodes, ushort[] root)
    {
        _nodes = nodes;
        _root = root;
    }

    public static ContextGraph? FromPhrases(IReadOnlyList<string> pieces, uint[] allowedIds, IEnumerable<string> phrases, float score = DefaultScore)
    {
        if (score <= 0 || !float.IsFinite(score)) score = DefaultScore;
        var bpe = new BpeEncoder(pieces, allowedIds);
        var seqs = new List<uint[]>();
        foreach (string raw in phrases.Take(MaxPhrases * 2))
        {
            string trimmed = raw.Trim();
            if (trimmed.Length == 0) continue;
            var variants = new List<string> { trimmed };
            string lower = trimmed.ToLowerInvariant();
            if (lower != trimmed) variants.Add(lower);
            string titled = TitleCase(lower);
            if (titled != trimmed && titled != lower) variants.Add(titled);
            foreach (string v in variants)
            {
                uint[]? ids = bpe.EncodePhrase(v);
                if (ids is null || ids.Length < 2 || ids.Length > 12) continue;
                if (seqs.Any(s => s.SequenceEqual(ids))) continue;
                seqs.Add(ids);
            }
        }
        if (seqs.Count == 0) return null;
        return FromTokenSeqs(seqs, pieces.Count, score);
    }

    static ContextGraph FromTokenSeqs(List<uint[]> seqs, int vocabSize, float score)
    {
        var nodes = new List<Node> { new() };
        var isEnd = new List<bool> { false };
        foreach (uint[] seq in seqs)
        {
            int cur = 0;
            foreach (uint tok in seq)
            {
                int? found = null;
                for (int e = 0; e < nodes[cur].Edges.Count; e++)
                    if (nodes[cur].Edges[e].Tok == tok) { found = nodes[cur].Edges[e].Next; break; }
                if (found is int nxt) cur = nxt;
                else
                {
                    if (nodes.Count >= ushort.MaxValue) break;
                    ushort next = (ushort)nodes.Count;
                    nodes[cur].Edges.Add((tok, next));
                    nodes.Add(new Node());
                    isEnd.Add(false);
                    cur = next;
                }
            }
            isEnd[cur] = true;
        }
        foreach (Node n in nodes)
            n.Edges.Sort((a, b) => a.Tok.CompareTo(b.Tok));

        var q = new Queue<int>();
        foreach (var (_, child) in nodes[0].Edges.ToList())
        {
            int c = child;
            nodes[c].Fail = 0;
            if (isEnd[c]) { nodes[c].Output = score; nodes[c].Pending = 0; }
            else nodes[c].Pending = score;
            q.Enqueue(c);
        }
        while (q.Count > 0)
        {
            int u = q.Dequeue();
            float uPending = nodes[u].Pending;
            foreach (var (tok, child) in nodes[u].Edges.ToList())
            {
                int c = child;
                if (isEnd[c]) { nodes[c].Output = uPending + score; nodes[c].Pending = 0; }
                else nodes[c].Pending = uPending + score;
                int f = nodes[u].Fail;
                while (f != 0 && FindEdge(nodes[f].Edges, tok) is null)
                    f = nodes[f].Fail;
                nodes[c].Fail = FindEdge(nodes[f].Edges, tok) ?? 0;
                q.Enqueue(c);
            }
        }

        var root = new ushort[Math.Max(vocabSize, 1)];
        foreach (var (tok, child) in nodes[0].Edges)
            if (tok < (uint)root.Length) root[tok] = child;
        return new ContextGraph(nodes.ToArray(), root);
    }

    public (ushort Next, float Delta) Step(ushort state, uint tokenId)
    {
        if (state == 0)
        {
            ushort next = tokenId < (uint)_root.Length ? _root[tokenId] : (ushort)0;
            if (next == 0) return (0, 0);
            Node n = _nodes[next];
            return (next, n.Pending + n.Output);
        }
        Node prev = _nodes[state];
        float prevPending = prev.Pending;
        int cur = state;
        ushort nextId;
        while (true)
        {
            Node cn = _nodes[cur];
            ushort? hit = FindEdge(cn.Edges, tokenId);
            if (hit is ushort h) { nextId = h; break; }
            if (cur == 0) { nextId = 0; break; }
            cur = cn.Fail;
            if (cur == 0)
            {
                nextId = tokenId < (uint)_root.Length ? _root[tokenId] : (ushort)0;
                break;
            }
        }
        if (nextId == 0) return (0, -prevPending);
        Node nn = _nodes[nextId];
        return (nextId, nn.Pending + nn.Output - prevPending);
    }

    public float Delta(ushort state, uint tokenId) => Step(state, tokenId).Delta;
    public float Finalize(ushort state) => -_nodes[state].Pending;

    static ushort? FindEdge(List<(uint Tok, ushort Next)> edges, uint tok)
    {
        if (edges.Count <= 8)
        {
            foreach (var (t, n) in edges) if (t == tok) return n;
            return null;
        }
        int lo = 0, hi = edges.Count - 1;
        while (lo <= hi)
        {
            int mid = (lo + hi) / 2;
            uint t = edges[mid].Tok;
            if (t == tok) return edges[mid].Next;
            if (t < tok) lo = mid + 1; else hi = mid - 1;
        }
        return null;
    }

    static string TitleCase(string lower)
    {
        if (lower.Length == 0) return lower;
        return char.ToUpperInvariant(lower[0]) + lower[1..];
    }

    sealed class Node
    {
        public List<(uint Tok, ushort Next)> Edges { get; } = new();
        public ushort Fail;
        public float Pending;
        public float Output;
    }

    sealed class BpeEncoder
    {
        readonly IReadOnlyList<string> _pieces;
        readonly List<uint> _allowed;

        public BpeEncoder(IReadOnlyList<string> pieces, uint[] allowedIds)
        {
            _pieces = pieces;
            _allowed = allowedIds
                .Where(id => id != 0 && id != EouToken
                    && id < (uint)pieces.Count
                    && id != AsrModel.EouTokenId
                    && pieces[(int)id].Length > 0
                    && pieces[(int)id][0] != '<')
                .Distinct()
                .OrderBy(x => x)
                .ToList();
        }

        public uint[]? EncodePhrase(string phrase)
        {
            var output = new List<uint>();
            foreach (string w in phrase.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            {
                uint[]? ids = EncodeWord(w);
                if (ids is null) return null;
                output.AddRange(ids);
            }
            return output.Count == 0 ? null : output.ToArray();
        }

        internal uint[]? EncodeWord(string word)
        {
            if (word.Length == 0) return null;
            string s = "▁" + word;
            int n = s.Length;
            var dpCnt = new int[n + 1];
            var dpSum = new ulong[n + 1];
            var dpPrev = new int[n + 1];
            var dpId = new uint[n + 1];
            for (int i = 0; i <= n; i++) { dpCnt[i] = int.MaxValue; dpSum[i] = ulong.MaxValue; }
            dpCnt[0] = 0; dpSum[0] = 0;
            for (int pos = 0; pos < n; pos++)
            {
                if (dpCnt[pos] == int.MaxValue) continue;
                string rem = s[pos..];
                foreach (uint id in _allowed)
                {
                    string p = _pieces[(int)id];
                    int plen = p.Length;
                    if (plen == 0 || plen > rem.Length || !rem.StartsWith(p, StringComparison.Ordinal)) continue;
                    int next = pos + plen;
                    int ncnt = dpCnt[pos] + 1;
                    ulong nsum = dpSum[pos] + id;
                    if (ncnt < dpCnt[next] || (ncnt == dpCnt[next] && nsum < dpSum[next]))
                    {
                        dpCnt[next] = ncnt; dpSum[next] = nsum; dpPrev[next] = pos; dpId[next] = id;
                    }
                }
            }
            if (dpCnt[n] == int.MaxValue) return null;
            var outIds = new List<uint>(dpCnt[n]);
            int cur = n;
            while (cur > 0)
            {
                outIds.Add(dpId[cur]);
                int prev = dpPrev[cur];
                if (prev >= cur) return null;
                cur = prev;
            }
            outIds.Reverse();
            return outIds.ToArray();
        }
    }
}
