package types

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestMatchTypeIsContextEnrichment pins the classification behind
// meta.rerank.result_count: parent, nearby and relation rows are the context
// rows result assembly appends after the ranked primary results, outside
// match_count. The serialized enum values are part of the retrieval API
// contract (0=vector, 1=keyword, 2=nearby, 4=parent, 5=relation) and must not
// shift.
func TestMatchTypeIsContextEnrichment(t *testing.T) {
	assert.False(t, MatchTypeEmbedding.IsContextEnrichment())
	assert.Equal(t, 0, int(MatchTypeEmbedding), "vector hit enum value is part of the API contract")
	assert.Equal(t, 1, int(MatchTypeKeywords), "keyword hit enum value is part of the API contract")
	assert.False(t, MatchTypeKeywords.IsContextEnrichment())

	assert.True(t, MatchTypeNearByChunk.IsContextEnrichment())
	assert.Equal(t, 2, int(MatchTypeNearByChunk), "nearby-chunk enum value is part of the API contract")
	assert.True(t, MatchTypeParentChunk.IsContextEnrichment())
	assert.Equal(t, 4, int(MatchTypeParentChunk), "parent-chunk enum value is part of the API contract")
	assert.True(t, MatchTypeRelationChunk.IsContextEnrichment())
	assert.Equal(t, 5, int(MatchTypeRelationChunk), "relation-chunk enum value is part of the API contract")

	// Non-search match types are not enrichment rows either.
	assert.False(t, MatchTypeHistory.IsContextEnrichment())
	assert.False(t, MatchTypeGraph.IsContextEnrichment())
	assert.False(t, MatchType(99).IsContextEnrichment())
}
