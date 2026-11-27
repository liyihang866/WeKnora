package service

import (
	"context"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/Tencent/WeKnora/internal/application/repository"
	"github.com/Tencent/WeKnora/internal/types"
)

// TestNormalizedMatchCount pins the contract that a non-positive MatchCount
// resolves to the service-wide retrieval depth. The regression this guards is
// severe and silent: a caller that omitted match_count reached the truncation
// step with 0, which sliced the deduplicated chunk list to [:0] and turned a
// successful retrieval into an empty response. A negative value panicked on
// the same slice bound.
//
// The fallback shares DefaultRetrievalTopK with the over-retrieval floor on
// purpose: with no explicit MatchCount the `*5` amplification in HybridSearch
// collapses, so that floor alone decides the per-retriever depth and a larger
// truncation bound could never yield more results.
func TestNormalizedMatchCount(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name      string
		requested int
		want      int
	}{
		{name: "omitted arrives as zero", requested: 0, want: types.DefaultRetrievalTopK},
		{name: "negative cannot index a slice", requested: -1, want: types.DefaultRetrievalTopK},
		{name: "explicit value is honored", requested: 3, want: 3},
		{name: "large explicit value is clamped to the pool", requested: 10000, want: maxRetrievalPoolSize},
		{name: "overflow-sized value is clamped", requested: 1 << 62, want: maxRetrievalPoolSize},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tt.want, normalizedMatchCount(tt.requested))
		})
	}
}

// TestProcessSearchResultsMatchCountCapsPrimaryRowsOnly pins the hybrid-search
// row-count contract: match_count=2 can legitimately return 3 rows.
// The truncation is real, but it bounds only the ranked primary rows — the
// vector/keyword hits. Context enrichment (parent / nearby / relation chunks
// of the selected hits) is appended afterwards and is deliberately NOT
// truncated: its rows ride outside match_count, so len(results) can exceed
// the requested count. A final hard truncation here would strip the context
// rows the enrichment stage exists to provide.
func TestProcessSearchResultsMatchCountCapsPrimaryRowsOnly(t *testing.T) {
	svc, db := newKnowledgeSharedAccessService(t, nil)
	require.NoError(t, db.AutoMigrate(&types.Chunk{}))
	search := &knowledgeBaseService{kgRepo: svc.repo, chunkRepo: repository.NewChunkRepository(db)}
	ctx := newSharedAccessContext()
	seedKnowledge(t, db, &types.Knowledge{
		ID: "doc", TenantID: 1, KnowledgeBaseID: "kb", Type: "file", ParseStatus: types.ParseStatusCompleted,
	})
	// Three ranked hits, each with a next-neighbor chunk in storage. Only the
	// neighbors of the rows that survive the match_count cut may come back.
	for _, id := range []string{"hit-1", "hit-2", "hit-3"} {
		require.NoError(t, db.Create(&types.Chunk{
			ID: id, TenantID: 1, KnowledgeBaseID: "kb", KnowledgeID: "doc",
			Content: id, ChunkType: types.ChunkTypeText, IsEnabled: true, IndexStatus: "ready",
			NextChunkID: "next-" + id,
		}).Error)
		require.NoError(t, db.Create(&types.Chunk{
			ID: "next-" + id, TenantID: 1, KnowledgeBaseID: "kb", KnowledgeID: "doc",
			Content: "neighbor of " + id, ChunkType: types.ChunkTypeText, IsEnabled: true, IndexStatus: "ready",
		}).Error)
	}
	hits := []*types.IndexWithScore{
		{ChunkID: "hit-1", KnowledgeID: "doc", Score: 0.9},
		{ChunkID: "hit-2", KnowledgeID: "doc", Score: 0.8},
		{ChunkID: "hit-3", KnowledgeID: "doc", Score: 0.7},
	}

	// Without enrichment the response is exactly the match_count ranked rows.
	trimmed, err := search.processSearchResults(ctx, hits, 2, true)
	require.NoError(t, err)
	primaryIDs := make([]string, 0, len(trimmed))
	for _, row := range trimmed {
		primaryIDs = append(primaryIDs, row.ID)
	}
	require.Equal(t, []string{"hit-1", "hit-2"}, primaryIDs,
		"match_count must cap the ranked primary rows")

	// With enrichment the two primary rows stay capped, but their context
	// rows are appended on top — and only THEIR neighbors come back.
	enriched, err := search.processSearchResults(ctx, hits, 2, false)
	require.NoError(t, err)
	require.Len(t, enriched, 4,
		"two primary rows plus the two context rows of the selected hits")
	require.Equal(t, "hit-1", enriched[0].ID)
	require.Equal(t, "hit-2", enriched[1].ID)
	contextRows := enriched[2:]
	ids := make([]string, 0, len(contextRows))
	for _, row := range contextRows {
		require.Truef(t, row.MatchType.IsContextEnrichment(),
			"row %s must be marked as a context row, got match_type %d", row.ID, row.MatchType)
		require.Equal(t, types.MatchTypeNearByChunk, row.MatchType)
		require.Zerof(t, row.Score, "nearby row %s must carry score 0", row.ID)
		ids = append(ids, row.ID)
	}
	sort.Strings(ids)
	require.Equal(t, []string{"next-hit-1", "next-hit-2"}, ids,
		"enrichment must follow only the rows inside match_count, never the dropped hit-3")
}

// TestCountPrimaryResults pins what meta.rerank.result_count counts: the
// ranked primary rows of an assembled result set, never the context rows
// (match_type 2/4/5). The production report observed result_count=2 against 3
// data rows — two rerank-kept hits plus one nearby-chunk context row — which
// is this exact shape.
func TestCountPrimaryResults(t *testing.T) {
	results := []*types.SearchResult{
		{ID: "vector-hit", MatchType: types.MatchTypeEmbedding, Score: 0.9},
		{ID: "keyword-hit", MatchType: types.MatchTypeKeywords, Score: 0.8},
		{ID: "nearby", MatchType: types.MatchTypeNearByChunk, Score: 0},
		{ID: "parent", MatchType: types.MatchTypeParentChunk, Score: 0.9},
		{ID: "relation", MatchType: types.MatchTypeRelationChunk, Score: 0},
	}
	require.Equal(t, 2, countPrimaryResults(results),
		"result_count must count only the ranked primary rows")
	require.Equal(t, 0, countPrimaryResults(nil))
	require.Equal(t, 0, countPrimaryResults([]*types.SearchResult{nil}))
}

// TestIterativeRetrieve_CapsSeedTopK guards the FAQ iterative path against an
// unbounded caller-supplied MatchCount. The seed is MatchCount*3 and doubles
// each round, so without the cap a single request could ask a vector store for
// hundreds of thousands of rows.
func TestIterativeRetrieve_CapsSeedTopK(t *testing.T) {
	t.Parallel()
	// canned is nil, so the first iteration retrieves nothing and the loop
	// breaks — leaving group.TopK at exactly the seed value under test.
	empty := &fakeRetrieveEngineService{
		engineType: types.PostgresRetrieverEngineType,
		support:    []types.RetrieverType{types.VectorRetrieverType},
	}
	groups := []*storeGroup{
		{
			Engine:     buildBoundComposite(t, empty),
			BaseParams: vectorParams("q"),
			TopK:       50,
			KBIDs:      []string{"kb-1"},
		},
	}
	s := &knowledgeBaseService{}
	ctx := context.WithValue(context.Background(), types.TenantIDContextKey, uint64(1))

	results, err := s.iterativeRetrieveWithDeduplication(ctx, groups, 100000, "q", 50)
	require.NoError(t, err)
	assert.Empty(t, results)
	assert.Equal(t, maxRetrievalPoolSize, groups[0].TopK,
		"seed TopK must be capped at the retrieval pool bound")
}
