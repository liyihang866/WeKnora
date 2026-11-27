package service

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/Tencent/WeKnora/internal/application/repository"
	"github.com/Tencent/WeKnora/internal/types"
	"github.com/Tencent/WeKnora/internal/types/interfaces"
)

// TestHybridSearchWithRerankDisabledCountsPrimaryRowsOnly pins the
// meta.rerank diagnostics of the rerank-disabled path of
// HybridSearchWithRerank. With rerank explicitly disabled the endpoint still
// reports diagnostics (outcome=disabled), and both counts must use the
// primary-row measure of the rerank-enabled path: candidate_count is the pool
// rerank would run on, result_count what that stage would keep. The guarded
// regression is counting every assembled row (len(results)) instead —
// HybridSearch appends context-enrichment rows (parent / nearby / relation,
// match_type 2/4/5) after the ranked primary rows, so with match_count=2 and
// one nearby row the diagnostics would report 3 and read as if rerank had
// dropped a row. Enrichment rows are never candidates: they are appended
// after the stage whose diagnostics these are.
//
// The search runs the real pipeline over a seeded store: one keyword-indexed
// KB bound to a fake engine answering with three ranked hits, match_count=2
// keeping the top two hits and their next-chunk context rows.
func TestHybridSearchWithRerankDisabledCountsPrimaryRowsOnly(t *testing.T) {
	svc, db := newKnowledgeSharedAccessService(t, nil)
	require.NoError(t, db.AutoMigrate(&types.KnowledgeBase{}, &types.Chunk{}))
	ctx := newSharedAccessContext()

	// Keyword-only KB bound to a store whose engine answers with three
	// ranked hits. No embedding model, so no vector stage runs and the
	// pipeline needs nothing beyond this store.
	const storeID = "00000000-0000-0000-0000-000000000001"
	engine := &fakeRetrieveEngineService{
		engineType: types.PostgresRetrieverEngineType,
		support:    []types.RetrieverType{types.KeywordsRetrieverType},
		canned: []*types.IndexWithScore{
			{ChunkID: "hit-1", KnowledgeID: "doc", Score: 0.9},
			{ChunkID: "hit-2", KnowledgeID: "doc", Score: 0.8},
			{ChunkID: "hit-3", KnowledgeID: "doc", Score: 0.7},
		},
	}
	boundStoreID := storeID
	require.NoError(t, db.Create(&types.KnowledgeBase{
		ID:               "kb",
		TenantID:         1,
		Name:             "kb",
		Type:             types.KnowledgeBaseTypeDocument,
		IndexingStrategy: types.IndexingStrategy{KeywordEnabled: true},
		VectorStoreID:    &boundStoreID,
	}).Error)
	seedKnowledge(t, db, &types.Knowledge{
		ID: "doc", TenantID: 1, KnowledgeBaseID: "kb", Type: "file", ParseStatus: types.ParseStatusCompleted,
	})
	// Three ranked hits, each with a next-neighbor chunk in storage. Only
	// the neighbors of the rows that survive the match_count cut may come
	// back.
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

	search := &knowledgeBaseService{
		repo:      repository.NewKnowledgeBaseRepository(db),
		kgRepo:    svc.repo,
		chunkRepo: repository.NewChunkRepository(db),
		retrieveEngine: &fakeFanoutRegistry{byStore: map[string]interfaces.RetrieveEngineService{
			storeID: engine,
		}},
		ownership: &fakeOwnership{owned: map[string]uint64{storeID: 1}},
	}

	disabled := false
	out, err := search.HybridSearchWithRerank(ctx, "kb", types.SearchParams{
		QueryText:  "q",
		MatchCount: 2,
		Rerank:     &types.RerankOptions{Enabled: &disabled},
	})
	require.NoError(t, err)

	// Two primary rows inside match_count, plus their context rows on top —
	// the exact shape that broke the count when it used len(results).
	require.Len(t, out.Results, 4,
		"two ranked primary rows plus the context rows of the selected hits")
	primary := 0
	for _, row := range out.Results {
		if row.MatchType.IsContextEnrichment() {
			require.Zerof(t, row.Score, "context row %s must carry score 0", row.ID)
		} else {
			primary++
		}
	}
	require.Equal(t, 2, primary, "match_count must cap the ranked primary rows")

	diag := out.Meta.Rerank
	require.NotNil(t, diag, "an explicitly disabled rerank still reports diagnostics")
	require.Equal(t, types.RerankOutcomeDisabled, diag.Outcome)
	require.Equal(t, primary, diag.ResultCount,
		"result_count must count only the ranked primary rows, never the context rows")
	require.Equal(t, primary, diag.CandidateCount,
		"candidate_count must be the pool rerank would run on: the primary rows, never the context rows")
	require.Equal(t, countPrimaryResults(out.Results), diag.ResultCount,
		"both diagnostics counts must agree with the primary-row measure of the enabled path")
}
