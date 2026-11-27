package types

// SourceType represents the type of content source
type SourceType int

const (
	ChunkSourceType   SourceType = iota // Source is a text chunk
	PassageSourceType                   // Source is a passage
	SummarySourceType                   // Source is a summary
	// ImageSourceType is an image embedded by a multimodal embedding model.
	// Its vector lives in the text space but scores lower against a text
	// query than text does, and its Content is not what was embedded, so
	// retrieval gives it its own threshold and never counts it as a
	// keyword hit.
	ImageSourceType
)

// MatchType represents the type of matching algorithm.
//
// Values 0 and 1 (embedding, keywords) mark the ranked primary results of a
// retrieval API call: they are what match_count counts. Values 2, 4 and 5
// mark context-enrichment rows that result assembly appends after the
// primary results (see IsContextEnrichment): they are context, not hits, and
// are not counted against match_count.
type MatchType int

const (
	MatchTypeEmbedding MatchType = iota
	MatchTypeKeywords
	MatchTypeNearByChunk
	MatchTypeHistory
	MatchTypeParentChunk   // 父Chunk匹配类型
	MatchTypeRelationChunk // 关系Chunk匹配类型
	MatchTypeGraph
	MatchTypeWebSearch    // 网络搜索匹配类型
	MatchTypeDirectLoad   // Deprecated: reserved to preserve serialized enum values
	MatchTypeDataAnalysis // 数据分析匹配类型
)

// IsContextEnrichment reports whether a match type marks a context row that
// result assembly appends after the ranked primary results of a search:
// nearby chunks (2, the previous/next chunk of a hit, score 0), parent
// chunks (4, inheriting the hit's score) and relation chunks (5, score 0).
// These rows ride outside match_count, so a retrieval response can hold more
// rows than the requested match_count.
func (m MatchType) IsContextEnrichment() bool {
	switch m {
	case MatchTypeNearByChunk, MatchTypeParentChunk, MatchTypeRelationChunk:
		return true
	default:
		return false
	}
}

// IndexInfo contains information about indexed content
type IndexInfo struct {
	ID              string     // Unique identifier
	Content         string     // Content text
	SourceID        string     // ID of the source document
	SourceType      SourceType // Type of the source
	ChunkID         string     // ID of the text chunk
	KnowledgeID     string     // ID of the knowledge
	KnowledgeBaseID string     // ID of the knowledge base
	KnowledgeType   string     // Type of the knowledge (e.g., "faq", "manual")
	TagID           string     // Tag ID for categorization (used for FAQ priority filtering)
	IsEnabled       bool       // Whether the chunk is enabled for retrieval
	IsRecommended   bool       // Whether the chunk is recommended
}
