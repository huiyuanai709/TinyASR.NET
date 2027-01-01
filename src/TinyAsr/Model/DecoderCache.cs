namespace TinyAsr.Model;

/// <summary>
/// Per-search trie of decoder states keyed by (parent history node, next token).
/// Node 0 is the initial decoder state. The decoder state after a token depends only on the
/// previous decoder state and that token, so a trie over the token history is exact for any length.
/// Keys are packed into a single long, so lookups allocate nothing.
/// </summary>
sealed class DecoderCache
{
    readonly Dictionary<long, DecodingState> _nodes = new();
    int _nextNode = 1;

    public int Lookups { get; set; }
    public int Hits { get; set; }
    public int Count => _nodes.Count;

    static long Key(int parent, uint token) => ((long)parent << 32) | token;

    public bool TryGet(int parent, uint token, out DecodingState? state)
        => _nodes.TryGetValue(Key(parent, token), out state);

    /// <summary>Stores a private immutable clone of <paramref name="state"/> and returns its new node id.</summary>
    public int Add(int parent, uint token, DecodingState state)
    {
        int node = _nextNode++;
        DecodingState stored = state.Clone();
        stored.Cached = true;
        stored.NodeId = node;
        _nodes[Key(parent, token)] = stored;
        return node;
    }
}
