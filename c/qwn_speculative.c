#include "qwn_speculative.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

uint64_t qwn_speculative_hash_context(const int *tokens, int count) {
    if (!tokens || count <= 0) return 0ULL;
    int start = count > 8 ? count - 8 : 0;
    uint64_t hash = 14695981039346656037ULL;
    for (int i = start; i < count; i++) {
        hash ^= (uint64_t)(unsigned int)tokens[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

int get_optimal_draft_length(const SpeculationCache *cache) {
    /* Four is a configuration default, not an observed acceptance result. */
    if (!cache || cache->total_drafted < 4) return 4;
    if (cache->acceptance_rate > 0.90f) return 8;
    if (cache->acceptance_rate > 0.70f) return 5;
    return 3;
}

int qwn_speculative_engine_init(QwnSpeculativeEngine *engine,
                                QwnDecoder *target, QwnDecoder *draft,
                                int cache_capacity) {
    if (!engine) return -1;
    memset(engine, 0, sizeof(*engine));
    engine->target_decoder = target;
    engine->draft_decoder = draft;
    engine->max_draft_tokens = 4;
    engine->min_acceptance_rate = 0.0f;
    engine->use_bidirectional = false;
    engine->acceptance_rate_avg = 0.0f;
    engine->cache.capacity = cache_capacity > 0 ? cache_capacity : QWN_SPEC_DEFAULT_CACHE_SIZE;
    engine->cache.entries = (SpeculationCacheEntry *)calloc(
        (size_t)engine->cache.capacity, sizeof(SpeculationCacheEntry));
    if (!engine->cache.entries) {
        memset(engine, 0, sizeof(*engine));
        return -1;
    }
    return 0;
}

void qwn_speculative_engine_free(QwnSpeculativeEngine *engine) {
    if (!engine) return;
    free(engine->cache.entries);
    memset(engine, 0, sizeof(*engine));
}

int qwn_speculative_cache_lookup(SpeculationCache *cache, uint64_t hash,
                                 int *out_tokens, float *out_probs, int max_len) {
    if (!cache || !cache->entries || hash == 0 || !out_tokens || max_len <= 0)
        return 0;
    cache->total_lookups++;
    for (int i = 0; i < cache->count; i++) {
        SpeculationCacheEntry *entry = &cache->entries[i];
        if (entry->hash != hash || entry->token_count <= 0) continue;
        entry->lru_timestamp = ++cache->current_lru_clock;
        cache->total_hits++;
        int copied = entry->token_count < max_len ? entry->token_count : max_len;
        for (int k = 0; k < copied; k++) {
            out_tokens[k] = entry->draft_tokens[k];
            if (out_probs) out_probs[k] = entry->draft_probabilities[k];
        }
        return copied;
    }
    return 0;
}

void qwn_speculative_cache_insert(SpeculationCache *cache, uint64_t hash,
                                  const int *tokens, const float *probs, int len) {
    if (!cache || !cache->entries || hash == 0 || !tokens || len <= 0) return;
    if (len > QWN_SPEC_MAX_DRAFT) len = QWN_SPEC_MAX_DRAFT;
    int slot = -1;
    for (int i = 0; i < cache->count; i++) {
        if (cache->entries[i].hash == hash) { slot = i; break; }
    }
    if (slot < 0 && cache->count < cache->capacity) slot = cache->count++;
    if (slot < 0) {
        uint64_t oldest = UINT64_MAX;
        slot = 0;
        for (int i = 0; i < cache->capacity; i++) {
            if (cache->entries[i].lru_timestamp < oldest) {
                oldest = cache->entries[i].lru_timestamp;
                slot = i;
            }
        }
    }
    SpeculationCacheEntry *entry = &cache->entries[slot];
    memset(entry, 0, sizeof(*entry));
    entry->hash = hash;
    entry->token_count = len;
    entry->lru_timestamp = ++cache->current_lru_clock;
    for (int i = 0; i < len; i++) {
        entry->draft_tokens[i] = tokens[i];
        entry->draft_probabilities[i] = probs ? probs[i] : 0.0f;
    }
}

void qwn_speculative_cache_update_rate(SpeculationCache *cache, int drafted,
                                       int accepted) {
    if (!cache || drafted <= 0 || accepted < 0 || accepted > drafted) return;
    cache->total_drafted += (uint64_t)drafted;
    cache->total_accepted += (uint64_t)accepted;
    cache->acceptance_rate = cache->total_drafted > 0 ?
        (float)cache->total_accepted / (float)cache->total_drafted : 0.0f;
}

int qwn_spec_ring_push(QwnSpeculativeEngine *engine, int token) {
    if (!engine) return -1;
    if (engine->ring_count == QWN_SPEC_RING_SIZE) {
        engine->ring_tail = (engine->ring_tail + 1) % QWN_SPEC_RING_SIZE;
        engine->ring_count--;
    }
    engine->ring_buffer[engine->ring_head] = token;
    engine->ring_head = (engine->ring_head + 1) % QWN_SPEC_RING_SIZE;
    engine->ring_count++;
    return 0;
}

int qwn_spec_ring_pop(QwnSpeculativeEngine *engine, int *out_token) {
    if (!engine || !out_token || engine->ring_count <= 0) return -1;
    *out_token = engine->ring_buffer[engine->ring_tail];
    engine->ring_tail = (engine->ring_tail + 1) % QWN_SPEC_RING_SIZE;
    engine->ring_count--;
    return 0;
}

void qwn_spec_ring_clear(QwnSpeculativeEngine *engine) {
    if (!engine) return;
    engine->ring_head = engine->ring_tail = engine->ring_count = 0;
}

/* These legacy entry points deliberately do not invent draft tokens or
 * acceptance results.  The typed QwnSpecContext path is the only execution
 * path and fails closed until a compatible native draft is available. */
void qwn_generate_draft_sequence(QwnDecoder *draft_decoder, const int *context,
                                 int context_len, int *draft_tokens,
                                 float *draft_probs, int n_draft_tokens) {
    (void)draft_decoder; (void)context; (void)context_len;
    if (draft_tokens && n_draft_tokens > 0)
        memset(draft_tokens, 0, (size_t)n_draft_tokens * sizeof(*draft_tokens));
    if (draft_probs && n_draft_tokens > 0)
        memset(draft_probs, 0, (size_t)n_draft_tokens * sizeof(*draft_probs));
}

int qwn_verify_and_accept(QwnSpeculativeEngine *engine, const int *draft_tokens,
                          int n_draft_tokens, const float *draft_probs,
                          int *accepted_tokens, float *target_probs) {
    (void)engine; (void)draft_tokens; (void)n_draft_tokens;
    (void)draft_probs; (void)accepted_tokens; (void)target_probs;
    return 0;
}

int qwn_speculative_forward(QwnSpeculativeEngine *engine, const int *prompt,
                            int prompt_len, int *output, int max_tokens,
                            float temperature) {
    (void)engine; (void)prompt; (void)prompt_len; (void)output;
    (void)max_tokens; (void)temperature;
    return QWN_SPEC_REQUIRES_COMPATIBLE_DRAFT_MODEL;
}

int qwn_speculative_generate_stream(QwnSpeculativeEngine *engine,
                                    const int *prompt, int prompt_len,
                                    int max_tokens, float temperature,
                                    float top_p,
                                    void (*callback)(const char *, int, void *),
                                    void *opaque) {
    (void)engine; (void)prompt; (void)prompt_len; (void)max_tokens;
    (void)temperature; (void)top_p; (void)callback; (void)opaque;
    return QWN_SPEC_REQUIRES_COMPATIBLE_DRAFT_MODEL;
}

static double spec_now(void) {
#ifdef _WIN32
    static LARGE_INTEGER frequency;
    LARGE_INTEGER counter;
    if (frequency.QuadPart == 0) QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return (double)clock() / (double)CLOCKS_PER_SEC;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
}

static uint64_t spec_hash_tokenizer(const QwnDecoder *decoder) {
    uint64_t hash = 1469598103934665603ULL;
    if (!decoder || !decoder->tokenizer.id2str || decoder->tokenizer.n_ids <= 0) return 0;
    for (int id = 0; id < decoder->tokenizer.n_ids; id++) {
        const unsigned char *text = (const unsigned char *)decoder->tokenizer.id2str[id];
        if (!text) return 0;
        hash ^= (uint64_t)(id + 1);
        hash *= 1099511628211ULL;
        while (*text) { hash ^= *text++; hash *= 1099511628211ULL; }
        hash ^= 0xffu;
        hash *= 1099511628211ULL;
    }
    return hash;
}

int qwn_speculative_check_compatibility(const QwnDecoder *target,
                                        const QwnDecoder *draft,
                                        char *reason, size_t reason_size) {
    const char *message = "compatible";
    char target_sha[65] = {0};
    char draft_sha[65] = {0};
    if (target) {
        if (strcmp(target->model_sha256, "Deferred") == 0 && target->model_path[0]) {
            if (qwn_sha256_file_hex(target->model_path, target_sha) != 0) target_sha[0] = 0;
        } else {
            snprintf(target_sha, sizeof(target_sha), "%s", target->model_sha256);
        }
    }
    if (draft) {
        if (strcmp(draft->model_sha256, "Deferred") == 0 && draft->model_path[0]) {
            if (qwn_sha256_file_hex(draft->model_path, draft_sha) != 0) draft_sha[0] = 0;
        } else {
            snprintf(draft_sha, sizeof(draft_sha), "%s", draft->model_sha256);
        }
    }
    if (!target || !draft) message = "compatible native QWN draft model is required";
    else if (!target_sha[0] || !draft_sha[0] ||
             strcmp(target_sha, "Unavailable") == 0 ||
             strcmp(draft_sha, "Unavailable") == 0)
        message = "target and draft model hashes are unavailable";
    else if (target->cfg.vocab != draft->cfg.vocab ||
             target->tokenizer.n_ids != draft->tokenizer.n_ids)
        message = "target and draft vocabulary sizes differ";
    else if (target->cfg.bos_id != draft->cfg.bos_id ||
             target->cfg.eos_id != draft->cfg.eos_id)
        message = "target and draft special token IDs differ";
    else if (target->cfg.max_ctx != draft->cfg.max_ctx)
        message = "target and draft context policies differ";
    else if (spec_hash_tokenizer(target) == 0 ||
             spec_hash_tokenizer(target) != spec_hash_tokenizer(draft))
        message = "target and draft tokenizer token-ID mapping differs";
    /* Native QWN currently does not expose a validated chat-template identity.
     * Refuse compatibility rather than silently assuming templates match. */
    else message = "chat-template identity is unavailable in native QWN metadata";
    if (reason && reason_size) snprintf(reason, reason_size, "%s", message);
    return strcmp(message, "compatible") == 0 ? QWN_SPEC_OK :
           QWN_SPEC_REQUIRES_COMPATIBLE_DRAFT_MODEL;
}

static int spec_context_alloc(QwnSpecContext *ctx, QwnDecoder *target,
                              QwnDecoder *draft, int gamma, int native_mtp) {
    if (!ctx || !target) return QWN_SPEC_INVALID_ARGUMENT;
    memset(ctx, 0, sizeof(*ctx));
    ctx->target = target;
    ctx->draft = draft;
    ctx->native_mtp = native_mtp;
    ctx->gamma = gamma > 0 && gamma <= QWN_SPEC_MAX_GAMMA ? gamma : 4;
    ctx->top_p = 1.0f;
    ctx->rng_state = 0x853c49e6748fea9bULL;
    ctx->history_capacity = target->cfg.max_ctx > 0 ? target->cfg.max_ctx : 4096;
    ctx->history = (int *)malloc((size_t)ctx->history_capacity * sizeof(int));
    if (!ctx->history) return QWN_SPEC_INVALID_ARGUMENT;

    int vocab = target->cfg.vocab;
    ctx->draft_all_capacity = (size_t)QWN_SPEC_MAX_GAMMA * (size_t)vocab;
    ctx->probs_capacity = (size_t)vocab;
    ctx->draft_all = (float *)malloc(ctx->draft_all_capacity * sizeof(float));
    ctx->draft_probs = (float *)malloc(ctx->probs_capacity * sizeof(float));
    ctx->target_probs = (float *)malloc(ctx->probs_capacity * sizeof(float));
    if (!ctx->draft_all || !ctx->draft_probs || !ctx->target_probs) {
        free(ctx->history);
        free(ctx->draft_all);
        free(ctx->draft_probs);
        free(ctx->target_probs);
        memset(ctx, 0, sizeof(*ctx));
        return QWN_SPEC_INVALID_ARGUMENT;
    }
    snprintf(ctx->counters.status, sizeof(ctx->counters.status),
             native_mtp ? "NATIVE_MTP_READY" : "IMPLEMENTED_REQUIRES_COMPATIBLE_DRAFT_MODEL");
    return QWN_SPEC_OK;
}

int qwn_speculative_init(QwnSpecContext *ctx, QwnDecoder *target,
                         QwnDecoder *draft, int gamma) {
    char reason[160];
    if (!ctx || !target || !draft) return QWN_SPEC_REQUIRES_COMPATIBLE_DRAFT_MODEL;
    if (qwn_speculative_check_compatibility(target, draft, reason, sizeof(reason)) != QWN_SPEC_OK)
        return QWN_SPEC_REQUIRES_COMPATIBLE_DRAFT_MODEL;
    return spec_context_alloc(ctx, target, draft, gamma, 0);
}

int qwn_speculative_mtp_init(QwnSpecContext *ctx, QwnDecoder *target, int gamma) {
    int rc;
    if (!ctx || !target || !qwn_decoder_has_native_mtp(target))
        return QWN_SPEC_REQUIRES_COMPATIBLE_DRAFT_MODEL;
    rc = spec_context_alloc(ctx, target, NULL, gamma, 1);
    if (rc != QWN_SPEC_OK) return rc;
    ctx->mtp_snapshot_capacity = (size_t)(ctx->gamma + 1) *
                                 (size_t)target->cfg.hidden;
    ctx->mtp_state_snapshots = (float *)malloc(ctx->mtp_snapshot_capacity * sizeof(float));
    if (!ctx->mtp_state_snapshots) {
        qwn_speculative_free(ctx);
        return QWN_SPEC_INVALID_ARGUMENT;
    }
    return QWN_SPEC_OK;
}

#define QWN_SPEC_NGRAM_TABLE_SIZE 32768
#define QWN_SPEC_NGRAM_MASK (QWN_SPEC_NGRAM_TABLE_SIZE - 1)

static inline uint32_t spec_hash3(int a, int b, int c) {
    uint64_t h = 14695981039346656037ULL;
    h = (h ^ (uint64_t)(uint32_t)a) * 1099511628211ULL;
    h = (h ^ (uint64_t)(uint32_t)b) * 1099511628211ULL;
    h = (h ^ (uint64_t)(uint32_t)c) * 1099511628211ULL;
    return (uint32_t)((h ^ (h >> 23)) & QWN_SPEC_NGRAM_MASK);
}

static inline uint32_t spec_hash2(int a, int b) {
    uint64_t h = 14695981039346656037ULL;
    h = (h ^ (uint64_t)(uint32_t)a) * 1099511628211ULL;
    h = (h ^ (uint64_t)(uint32_t)b) * 1099511628211ULL;
    return (uint32_t)((h ^ (h >> 23)) & QWN_SPEC_NGRAM_MASK);
}

static inline uint32_t spec_hash6(const int *t) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 6; i++)
        h = (h ^ (uint64_t)(uint32_t)t[i]) * 1099511628211ULL;
    return (uint32_t)((h ^ (h >> 23)) & QWN_SPEC_NGRAM_MASK);
}

static int spec_argmax_logits(const float *logits, int vocab) {
    if (!logits || vocab <= 0) return 0;
    int best = 0;
    float max_val = logits[0];
    for (int i = 1; i < vocab; i++) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            best = i;
        }
    }
    return best;
}

static void spec_emit_decoded(const QwnDecoder *decoder, int token,
                              void (*callback)(const char *, int, void *),
                              void *opaque) {
    if (!callback || !decoder || token < 0 || token >= decoder->tokenizer.n_ids) return;
    char text[512];
    int n = tok_decode((Tok *)&decoder->tokenizer, &token, 1, text, (int)sizeof(text) - 1);
    if (n > 0) {
        callback(text, n, opaque);
        return;
    }
    if (decoder->tokenizer.id2str && decoder->tokenizer.id2str[token]) {
        const char *s = decoder->tokenizer.id2str[token];
        callback(s, (int)strlen(s), opaque);
    }
}

int qwn_speculative_self_init(QwnSpecContext *ctx, QwnDecoder *target, int gamma) {
    int rc;
    if (!ctx || !target) return QWN_SPEC_INVALID_ARGUMENT;
    int eff_gamma = (gamma > 0 && gamma <= QWN_SPEC_MAX_GAMMA) ? gamma : 6;
    rc = spec_context_alloc(ctx, target, NULL, eff_gamma, 0);
    if (rc != QWN_SPEC_OK) return rc;
    ctx->self_ngram = 1;
    ctx->verify_logits_capacity = (size_t)(QWN_SPEC_MAX_GAMMA + 1) * (size_t)target->cfg.vocab;
    ctx->verify_logits = (float *)malloc(ctx->verify_logits_capacity * sizeof(float));
    ctx->ngram3_pos = (int *)malloc(4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    ctx->ngram2_pos = (int *)malloc(4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    ctx->ngram6_pos = (int *)malloc(4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    ctx->pattern_cache.capacity = QWN_SPEC_DEFAULT_CACHE_SIZE;
    ctx->pattern_cache.entries = (SpeculationCacheEntry *)calloc(
        (size_t)ctx->pattern_cache.capacity, sizeof(SpeculationCacheEntry));
    if (!ctx->verify_logits || !ctx->ngram3_pos || !ctx->ngram2_pos ||
        !ctx->ngram6_pos || !ctx->pattern_cache.entries ||
        qwn_decoder_checkpoint_init(target, &ctx->verify_cp) != 0) {
        qwn_speculative_free(ctx);
        return QWN_SPEC_INVALID_ARGUMENT;
    }
    memset(ctx->ngram3_pos, 0xff, 4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    memset(ctx->ngram2_pos, 0xff, 4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    memset(ctx->ngram6_pos, 0xff, 4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    ctx->verify_replay = qwn_decoder_ssm_replay_alloc(target, QWN_SPEC_MAX_GAMMA + 1);
    snprintf(ctx->counters.status, sizeof(ctx->counters.status), "SELF_NGRAM_READY");
    return QWN_SPEC_OK;
}

void qwn_speculative_free(QwnSpecContext *ctx) {
    if (!ctx) return;
    free(ctx->history);
    free(ctx->draft_all);
    free(ctx->draft_probs);
    free(ctx->target_probs);
    free(ctx->mtp_state_snapshots);
    free(ctx->verify_logits);
    free(ctx->ngram3_pos);
    free(ctx->ngram2_pos);
    free(ctx->ngram6_pos);
    free(ctx->pattern_cache.entries);
    qwn_decoder_checkpoint_free(&ctx->verify_cp);
    qwn_decoder_ssm_replay_free(ctx->verify_replay);
    memset(ctx, 0, sizeof(*ctx));
}

static float spec_random(QwnSpecContext *ctx) {
    uint64_t x = ctx->rng_state ? ctx->rng_state : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27; ctx->rng_state = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

static void spec_softmax(const float *logits, float *probabilities, int vocab,
                         float temperature) {
    float max_value = -INFINITY;
    float divisor = temperature > 0.0f ? temperature : 1.0f;
    for (int i = 0; i < vocab; i++) {
        float value = logits[i] / divisor;
        probabilities[i] = value;
        if (value > max_value) max_value = value;
    }
    float sum = 0.0f;
    for (int i = 0; i < vocab; i++) {
        probabilities[i] = expf(probabilities[i] - max_value);
        sum += probabilities[i];
    }
    if (sum <= 0.0f || !isfinite(sum)) {
        memset(probabilities, 0, (size_t)vocab * sizeof(float));
        probabilities[0] = 1.0f;
        return;
    }
    for (int i = 0; i < vocab; i++) probabilities[i] /= sum;
}

static int spec_sample(QwnSpecContext *ctx, const float *probabilities, int vocab) {
    if (ctx && ctx->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab; i++)
            if (probabilities[i] > probabilities[best]) best = i;
        return best;
    }
    float draw = spec_random(ctx), cumulative = 0.0f;
    for (int i = 0; i < vocab; i++) {
        cumulative += probabilities[i];
        if (draw <= cumulative) return i;
    }
    return vocab - 1;
}

static int spec_append_history(QwnSpecContext *ctx, int token) {
    if (ctx->history_count >= ctx->history_capacity) return QWN_SPEC_CONTEXT_LIMIT;
    ctx->history[ctx->history_count++] = token;
    return QWN_SPEC_OK;
}

static int spec_replay(QwnDecoder *decoder, const int *history, int count,
                       const float **logits) {
    qwn_decoder_reset(decoder);
    for (int i = 0; i < count; i++)
        if (qwn_decoder_forward(decoder, history[i], logits) != 0) return -1;
    return 0;
}

static void spec_emit(const QwnDecoder *decoder, int token,
                      void (*callback)(const char *, int, void *), void *opaque) {
    if (!callback || token < 0 || token >= decoder->tokenizer.n_ids) return;
    if (decoder->tokenizer.id2str && decoder->tokenizer.id2str[token]) {
        const char *text = decoder->tokenizer.id2str[token];
        callback(text, (int)strlen(text), opaque);
    }
}

static void spec_mtp_snapshot(const QwnSpecContext *ctx, int index,
                              int *position) {
    QwnDecoder *target = ctx->target;
    if (position) *position = target->mtp_position;
    memcpy(ctx->mtp_state_snapshots + (size_t)index * (size_t)target->cfg.hidden,
           target->mtp_state_hidden, (size_t)target->cfg.hidden * sizeof(float));
}

static void spec_mtp_restore(const QwnSpecContext *ctx, int index, int position) {
    QwnDecoder *target = ctx->target;
    target->mtp_position = position;
    target->mtp_chain_active = 1;
    memcpy(target->mtp_state_hidden,
           ctx->mtp_state_snapshots + (size_t)index * (size_t)target->cfg.hidden,
           (size_t)target->cfg.hidden * sizeof(float));
}

static int spec_mtp_generate(QwnSpecContext *ctx, const int *prompt,
                             int prompt_count, int max_new_tokens,
                             float temperature, float top_p,
                             void (*callback)(const char *, int, void *),
                             void *opaque) {
    const int vocab = ctx->target->cfg.vocab;
    const float *target_logits = NULL, *draft_logits = NULL;
    int generated = 0;
    int draft_tokens[QWN_SPEC_MAX_GAMMA];
    int emitted[QWN_SPEC_MAX_GAMMA + 1];
    if (!ctx->native_mtp || !qwn_decoder_has_native_mtp(ctx->target) ||
        !prompt || prompt_count <= 0 || max_new_tokens <= 0 ||
        top_p < 0.999999f || prompt_count > ctx->history_capacity)
        return QWN_SPEC_INVALID_ARGUMENT;

    qwn_decoder_reset(ctx->target);
    ctx->history_count = 0;
    ctx->temperature = temperature;
    ctx->top_p = top_p;
    memset(&ctx->counters, 0, sizeof(ctx->counters));
    snprintf(ctx->counters.status, sizeof(ctx->counters.status), "NATIVE_MTP_RUNNING");
    for (int i = 0; i < prompt_count; i++) {
        if (spec_append_history(ctx, prompt[i]) != QWN_SPEC_OK ||
            qwn_decoder_forward(ctx->target, prompt[i], &target_logits) != 0)
            return QWN_SPEC_CONTEXT_LIMIT;
        /* The MTP head reuses decoder->logits. Preserve the target
         * distribution before producing the MTP draft for this position. */
        spec_softmax(target_logits, ctx->target_probs, vocab, temperature);
        if (
            qwn_decoder_mtp_forward(ctx->target, prompt[i], &draft_logits) != 0)
            return QWN_SPEC_CONTEXT_LIMIT;
    }

    while (generated < max_new_tokens) {
        const int lookahead = ctx->gamma < max_new_tokens - generated ?
                              ctx->gamma : max_new_tokens - generated;
        int snapshot_positions[QWN_SPEC_MAX_GAMMA + 1];
        int accepted = 0, rejected = 0, emitted_count = 0;
        double draft_start = spec_now();
        spec_mtp_snapshot(ctx, 0, &snapshot_positions[0]);
        for (int k = 0; k < lookahead; k++) {
            spec_softmax(draft_logits, ctx->draft_all + (size_t)k * (size_t)vocab,
                         vocab, temperature);
            draft_tokens[k] = spec_sample(ctx,
                                          ctx->draft_all + (size_t)k * (size_t)vocab,
                                          vocab);
            ctx->counters.proposed_tokens++;
            if (qwn_decoder_mtp_forward_chain(ctx->target, draft_tokens[k],
                                                &draft_logits) != 0)
                return -1;
            spec_mtp_snapshot(ctx, k + 1, &snapshot_positions[k + 1]);
        }
        ctx->counters.draft_ms += (spec_now() - draft_start) * 1000.0;

        double verify_start = spec_now();
        for (int k = 0; k < lookahead; k++) {
            float *target_probs = ctx->target_probs;
            const float *draft_probs = ctx->draft_all + (size_t)k * (size_t)vocab;
            const int target_argmax = spec_sample(ctx, target_probs, vocab);
            const float p = target_probs[draft_tokens[k]];
            const float q = draft_probs[draft_tokens[k]];
            const int accepted_here = temperature <= 0.0f
                ? draft_tokens[k] == target_argmax
                : spec_random(ctx) <= (q > 0.0f ? fminf(1.0f, p / q) :
                                        (p > 0.0f ? 1.0f : 0.0f));
            if (accepted_here) {
                emitted[emitted_count++] = draft_tokens[k];
                accepted++;
                ctx->counters.accepted_tokens++;
                ctx->counters.committed_tokens++;
                if (spec_append_history(ctx, draft_tokens[k]) != QWN_SPEC_OK ||
                    qwn_decoder_forward(ctx->target, draft_tokens[k], &target_logits) != 0)
                    return -1;
                spec_softmax(target_logits, target_probs, vocab, temperature);
                ctx->counters.target_passes++;
                continue;
            }

            rejected = 1;
            ctx->counters.rejected_tokens++;
            double correction_start = spec_now();
            int correction;
            if (temperature <= 0.0f) {
                correction = target_argmax;
            } else {
                float residual_sum = 0.0f;
                for (int v = 0; v < vocab; v++) {
                    target_probs[v] = fmaxf(0.0f, target_probs[v] - draft_probs[v]);
                    residual_sum += target_probs[v];
                }
                if (residual_sum <= 0.0f) {
                    memcpy(target_probs, draft_probs, (size_t)vocab * sizeof(float));
                } else {
                    for (int v = 0; v < vocab; v++) target_probs[v] /= residual_sum;
                }
                correction = spec_sample(ctx, target_probs, vocab);
            }
            ctx->counters.correction_sampling_ms +=
                (spec_now() - correction_start) * 1000.0;
            spec_mtp_restore(ctx, accepted, snapshot_positions[accepted]);
            emitted[emitted_count++] = correction;
            ctx->counters.bonus_tokens++;
            ctx->counters.committed_tokens++;
            if (spec_append_history(ctx, correction) != QWN_SPEC_OK ||
                qwn_decoder_forward(ctx->target, correction, &target_logits) != 0)
                return -1;
            spec_softmax(target_logits, target_probs, vocab, temperature);
            if (qwn_decoder_mtp_forward_chain(ctx->target, correction, &draft_logits) != 0)
                return -1;
            ctx->counters.target_passes++;
            break;
        }
        ctx->counters.verification_ms += (spec_now() - verify_start) * 1000.0;
        if (!rejected && accepted == lookahead && generated + accepted < max_new_tokens) {
            const int bonus = spec_sample(ctx, ctx->target_probs, vocab);
            emitted[emitted_count++] = bonus;
            ctx->counters.bonus_tokens++;
            ctx->counters.committed_tokens++;
            if (spec_append_history(ctx, bonus) != QWN_SPEC_OK ||
                qwn_decoder_forward(ctx->target, bonus, &target_logits) != 0)
                return -1;
            spec_softmax(target_logits, ctx->target_probs, vocab, temperature);
            if (qwn_decoder_mtp_forward_chain(ctx->target, bonus, &draft_logits) != 0)
                return -1;
            ctx->counters.target_passes++;
        }
        for (int i = 0; i < emitted_count && generated < max_new_tokens; i++) {
            const int token = emitted[i];
            if (qwn_is_stop_token(&ctx->target->cfg, token)) goto done;
            generated++;
            spec_emit(ctx->target, token, callback, opaque);
        }
    }
done:
    ctx->total_drafted = (int)ctx->counters.proposed_tokens;
    ctx->total_accepted = (int)ctx->counters.accepted_tokens;
    ctx->counters.acceptance_rate = ctx->counters.proposed_tokens > 0
        ? (double)ctx->counters.accepted_tokens / (double)ctx->counters.proposed_tokens : 0.0;
    ctx->counters.effective_tokens_per_target_pass = ctx->counters.target_passes > 0
        ? (double)ctx->counters.committed_tokens / (double)ctx->counters.target_passes : 0.0;
    snprintf(ctx->counters.status, sizeof(ctx->counters.status), "NATIVE_MTP_COMPLETED");
    return generated;
}

static void spec_ngram_ring_push(int *slot4, int pos) {
    slot4[3] = slot4[2];
    slot4[2] = slot4[1];
    slot4[1] = slot4[0];
    slot4[0] = pos;
}

static void spec_ngram_index_append(QwnSpecContext *ctx, int token) {
    if (ctx->history_count >= ctx->history_capacity) return;
    int pos = ctx->history_count;
    ctx->history[ctx->history_count++] = token;
    if (ctx->ngram2_pos && pos >= 1) {
        size_t slot = (size_t)spec_hash2(ctx->history[pos - 1], token) * 4u;
        spec_ngram_ring_push(ctx->ngram2_pos + slot, pos);
    }
    if (ctx->ngram3_pos && pos >= 2) {
        size_t slot = (size_t)spec_hash3(ctx->history[pos - 2], ctx->history[pos - 1], token) * 4u;
        spec_ngram_ring_push(ctx->ngram3_pos + slot, pos);
    }
    if (ctx->ngram6_pos && pos >= 5) {
        size_t slot = (size_t)spec_hash6(ctx->history + pos - 5) * 4u;
        spec_ngram_ring_push(ctx->ngram6_pos + slot, pos);
    }
}

static int spec_ngram_propose(QwnSpecContext *ctx, int max_draft, int *draft_out) {
    int n = ctx->history_count;
    if (n < 2 || max_draft <= 0) return 0;
    if (max_draft > QWN_SPEC_MAX_GAMMA) max_draft = QWN_SPEC_MAX_GAMMA;

    /* 1. Basalt SuffixDrafter: check 4-way 6-gram long suffix + 4-way 3-gram slots;
     * longest exact backward match (up to 32 tokens) wins, ties break newest. */
    const int cur = n - 1;
    int best_end = -1;
    int best_len = 0;
    const int *tables[2] = { ctx->ngram6_pos, ctx->ngram3_pos };
    size_t slots[2] = { 0, 0 };
    int active[2] = { 0, 0 };
    if (ctx->ngram6_pos && n >= 6) {
        slots[0] = (size_t)spec_hash6(ctx->history + cur - 5) * 4u;
        active[0] = 1;
    }
    if (ctx->ngram3_pos && n >= 3) {
        slots[1] = (size_t)spec_hash3(ctx->history[cur - 2], ctx->history[cur - 1], ctx->history[cur]) * 4u;
        active[1] = 1;
    }
    for (int ti = 0; ti < 2; ti++) {
        if (!active[ti]) continue;
        const int *cand = tables[ti] + slots[ti];
        for (int w = 0; w < 4; w++) {
            int p = cand[w];
            if (p < 2 || p >= cur) continue;
            int len = 0;
            while (len < 32 && len <= p && ctx->history[p - len] == ctx->history[cur - len])
                len++;
            if (len >= 3 && (len > best_len || (len == best_len && p > best_end))) {
                best_len = len;
                best_end = p;
            }
        }
    }
    if (best_end >= 0 && best_len >= 3) {
        int avail = cur - best_end;
        int k = avail < max_draft ? avail : max_draft;
        for (int i = 0; i < k; i++) draft_out[i] = ctx->history[best_end + 1 + i];
        return k;
    }
    /* 2. Check pattern LRU cache for repeated multi-token idioms. */
    uint64_t ch = qwn_speculative_hash_context(ctx->history, n);
    int cached = qwn_speculative_cache_lookup(&ctx->pattern_cache, ch, draft_out, NULL, max_draft);
    if (cached > 0) return cached;
    /* 3. Fallback: 4-way 2-gram match (strictly capped to <= 2 tokens). */
    if (ctx->ngram2_pos && n >= 2) {
        size_t slot = (size_t)spec_hash2(ctx->history[cur - 1], ctx->history[cur]) * 4u;
        const int *cand = ctx->ngram2_pos + slot;
        for (int w = 0; w < 4; w++) {
            int p = cand[w];
            if (p >= 1 && p < cur &&
                ctx->history[p - 1] == ctx->history[cur - 1] &&
                ctx->history[p] == ctx->history[cur]) {
                int avail = cur - p;
                int cap2 = max_draft < 2 ? max_draft : 2;
                int k = avail < cap2 ? avail : cap2;
                for (int i = 0; i < k; i++) draft_out[i] = ctx->history[p + 1 + i];
                return k;
            }
        }
    }
    return 0;
}

static void spec_adapt_record(QwnSpecContext *ctx, int drafted, int accepted, double ms) {
    int di = drafted < 0 ? 0 : (drafted > 8 ? 8 : drafted);
    ctx->adapt_ms[di] = ctx->adapt_n[di] == 0 ? ms : 0.8 * ctx->adapt_ms[di] + 0.2 * ms;
    ctx->adapt_n[di]++;
    if (drafted > 0) {
        int idx = ctx->adapt_hist_head;
        ctx->adapt_hist_d[idx] = (uint8_t)drafted;
        ctx->adapt_hist_a[idx] = (uint8_t)accepted;
        ctx->adapt_hist_head = (idx + 1) % 48;
        if (ctx->adapt_hist_count < 48) ctx->adapt_hist_count++;
    }
}

/* openset-llm ADAPT throughput-expected-value selector for self-speculation. */
static int spec_adapt_choose(QwnSpecContext *ctx, int max_gamma) {
    int dmax = max_gamma < 0 ? 0 : (max_gamma > 8 ? 8 : max_gamma);
    if (dmax <= 0) return 0;
    ctx->adapt_steps++;
    /* Warm-start first 2 steps at max depth so suffix matches don't stall on d=0. */
    if (ctx->adapt_steps <= 2) return dmax;

    double q[8];
    for (int i = 0; i < dmax; i++) {
        double acc = 1.2, tri = 2.0; /* Beta prior mean 0.6 */
        for (int j = 0; j < ctx->adapt_hist_count; j++) {
            int hd = (int)ctx->adapt_hist_d[j];
            int ha = (int)ctx->adapt_hist_a[j];
            if (hd > i && ha >= i) {
                tri += 1.0;
                if (ha > i) acc += 1.0;
            }
        }
        q[i] = acc / tri;
    }
    const double kappa = 0.08;
    double T[9];
    int ref = -1;
    for (int d = 0; d <= dmax; d++) {
        if (ctx->adapt_n[d] > 0 && (ref < 0 || ctx->adapt_n[d] > ctx->adapt_n[ref]))
            ref = d;
    }
    for (int d = 0; d <= dmax; d++) {
        if (ctx->adapt_n[d] > 0) T[d] = ctx->adapt_ms[d];
        else if (ref >= 0) T[d] = ctx->adapt_ms[ref] * (1.0 + kappa * d) / (1.0 + kappa * ref);
        else T[d] = 1.0 + kappa * d;
        if (T[d] < 0.01) T[d] = 0.01;
    }
    int best = 0;
    double bestv = -1.0;
    double e = 1.0, chain = 1.0;
    for (int d = 0; d <= dmax; d++) {
        if (d > 0) {
            chain *= q[d - 1];
            e += chain;
        }
        double v = e / T[d];
        if (bestv < 0.0 || v > bestv * 1.02) {
            bestv = v;
            best = d;
        }
    }
    /* Periodic neighbor exploration so phase shifts (text -> code/JSON) recover fast. */
    if (ctx->adapt_steps % 16 == 8 && best + 1 <= dmax) best++;
    else if (ctx->adapt_steps % 16 == 0 && best - 1 >= 0) best--;
    return best;
}

static int spec_self_generate(QwnSpecContext *ctx, const int *prompt,
                              int prompt_count, int max_new_tokens,
                              float temperature, float top_p,
                              int resume_reused,
                              void (*callback)(const char *, int, void *),
                              void *opaque) {
    if (!ctx || !ctx->self_ngram || !ctx->target || !prompt ||
        prompt_count <= 0 || max_new_tokens <= 0 ||
        prompt_count + max_new_tokens > ctx->history_capacity)
        return QWN_SPEC_INVALID_ARGUMENT;

    QwnDecoder *target = ctx->target;
    const int vocab = target->cfg.vocab;
    double request_started = spec_now();
    memset(&target->generation_metrics, 0, sizeof(target->generation_metrics));
    target->generation_metrics.prompt_tokens = prompt_count;

    if (resume_reused <= 0 || resume_reused >= prompt_count) {
        qwn_decoder_reset(target);
        resume_reused = 0;
    }
    ctx->history_count = 0;
    ctx->temperature = temperature;
    ctx->top_p = top_p;
    memset(&ctx->counters, 0, sizeof(ctx->counters));
    memset(ctx->ngram3_pos, 0xff, 4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    memset(ctx->ngram2_pos, 0xff, 4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    memset(ctx->ngram6_pos, 0xff, 4u * QWN_SPEC_NGRAM_TABLE_SIZE * sizeof(int));
    memset(ctx->adapt_ms, 0, sizeof(ctx->adapt_ms));
    memset(ctx->adapt_n, 0, sizeof(ctx->adapt_n));
    ctx->adapt_hist_head = 0;
    ctx->adapt_hist_count = 0;
    ctx->adapt_steps = 0;
    snprintf(ctx->counters.status, sizeof(ctx->counters.status), "SELF_NGRAM_RUNNING");

    if (qwn_decoder_prefill(target, prompt + resume_reused, prompt_count - resume_reused) != 0)
        return QWN_SPEC_CONTEXT_LIMIT;
    for (int i = 0; i < prompt_count; i++) spec_ngram_index_append(ctx, prompt[i]);

    double decode_started = spec_now();
    target->generation_metrics.prefill_ms = (decode_started - request_started) * 1000.0;
    double first_token_at = 0.0;

    int generated = 0;
    int draft_tokens[QWN_SPEC_MAX_GAMMA];
    int cur_tok = spec_argmax_logits(target->logits, vocab);
    if (temperature > 0.0f) {
        spec_softmax(target->logits, ctx->target_probs, vocab, temperature);
        cur_tok = spec_sample(ctx, ctx->target_probs, vocab);
    }

    int max_gamma = ctx->gamma > 0 ? ctx->gamma : 8;
    if (max_gamma > 8) max_gamma = 8;
    const int use_cuda_spec = (target->qwn_cuda.resident_active &&
                               temperature <= 0.0f &&
                               target->qwn_cuda.resident_forward_greedy &&
                               target->qwn_cuda.resident_checkpoint_save &&
                               target->qwn_cuda.resident_checkpoint_restore &&
                               target->qwn_cuda.resident_verify_greedy) ? 1 : 0;
    QwnCudaTelemetry spec_telem;
    memset(&spec_telem, 0, sizeof(spec_telem));
    qwn_cuda_abi_header_init(&spec_telem.header, (uint32_t)sizeof(spec_telem));
    while (generated < max_new_tokens) {
        if (qwn_is_stop_token(&target->cfg, cur_tok)) break;
        if (first_token_at == 0.0) first_token_at = spec_now();
        spec_emit_decoded(target, cur_tok, callback, opaque);
        spec_ngram_index_append(ctx, cur_tok);
        generated++;
        if (generated >= max_new_tokens || target->position >= target->cfg.max_ctx) break;

        int remaining = max_new_tokens - generated;
        int ctx_avail = target->cfg.max_ctx - target->position - 1;
        int lookahead = spec_adapt_choose(ctx, max_gamma);
        if (lookahead > remaining) lookahead = remaining;
        if (lookahead > ctx_avail) lookahead = ctx_avail;
        if (!use_cuda_spec && target->prefill_capacity >= 2 &&
            lookahead + 1 > target->prefill_capacity)
            lookahead = target->prefill_capacity - 1;

        int k = 0;
        if (temperature <= 0.0f && lookahead >= 1) {
            double draft_start = spec_now();
            k = spec_ngram_propose(ctx, lookahead, draft_tokens);
            ctx->counters.draft_ms += (spec_now() - draft_start) * 1000.0;
        }

        if (k <= 0) {
            double step_t0 = spec_now();
            if (use_cuda_spec) {
                int32_t next_tok = 0;
                if (target->qwn_cuda.resident_forward_greedy(
                        &target->qwn_cuda.context, &target->qwn_cuda.resident,
                        (int32_t)cur_tok, (uint32_t)target->cfg.layers, -1, -1,
                        1.0f, 1.0f, &next_tok, NULL, NULL, &spec_telem) != QWN_CUDA_STATUS_OK)
                    return -1;
                target->position++;
                target->runtime_metrics.final_lm_head_calls++;
                cur_tok = (int)next_tok;
            } else {
                const float *target_logits = NULL;
                if (qwn_decoder_forward(target, cur_tok, &target_logits) != 0) return -1;
                if (temperature <= 0.0f) {
                    cur_tok = spec_argmax_logits(target_logits, vocab);
                } else {
                    spec_softmax(target_logits, ctx->target_probs, vocab, temperature);
                    cur_tok = spec_sample(ctx, ctx->target_probs, vocab);
                }
            }
            spec_adapt_record(ctx, 0, 0, (spec_now() - step_t0) * 1000.0);
            ctx->counters.target_passes++;
            ctx->counters.committed_tokens++;
            continue;
        }

        int batch[QWN_SPEC_MAX_GAMMA + 1];
        batch[0] = cur_tok;
        for (int i = 0; i < k; i++) batch[i + 1] = draft_tokens[i];
        int batch_n = k + 1;
        ctx->counters.proposed_tokens += (uint64_t)k;

        uint64_t prefix_hash = qwn_speculative_hash_context(ctx->history, ctx->history_count);
        uint32_t gpu_cp_pos = 0;
        int32_t gpu_verify_next[QWN_SPEC_MAX_GAMMA + 1];
        double verify_ms = 0.0;
        if (use_cuda_spec) {
            if (target->qwn_cuda.resident_checkpoint_save(
                    &target->qwn_cuda.context, &target->qwn_cuda.resident,
                    &gpu_cp_pos) != QWN_CUDA_STATUS_OK)
                return -1;
            double verify_start = spec_now();
            if (target->qwn_cuda.resident_verify_greedy(
                    &target->qwn_cuda.context, &target->qwn_cuda.resident,
                    (const int32_t *)batch, (uint32_t)batch_n,
                    (uint32_t)target->cfg.layers, 1,
                    gpu_verify_next, &spec_telem) != QWN_CUDA_STATUS_OK)
                return -1;
            verify_ms = (spec_now() - verify_start) * 1000.0;
            target->position = (int)gpu_cp_pos + batch_n;
            target->runtime_metrics.final_lm_head_calls++;
        } else {
            qwn_decoder_checkpoint_save(target, &ctx->verify_cp);
            double verify_start = spec_now();
            if (qwn_decoder_verify_batch(target, batch, batch_n,
                                         ctx->verify_logits, ctx->verify_replay) != 0)
                return -1;
            verify_ms = (spec_now() - verify_start) * 1000.0;
        }
        ctx->counters.verification_ms += verify_ms;
        ctx->counters.target_passes++;

        int accepted = 0;
        int hit_stop = 0;
        int next_tok = -1;
        for (int i = 0; i < k; i++) {
            int target_choice = use_cuda_spec
                ? (int)gpu_verify_next[i]
                : spec_argmax_logits(ctx->verify_logits + (size_t)i * (size_t)vocab, vocab);
            if (target_choice == draft_tokens[i]) {
                accepted++;
                ctx->counters.accepted_tokens++;
                spec_emit_decoded(target, draft_tokens[i], callback, opaque);
                spec_ngram_index_append(ctx, draft_tokens[i]);
                generated++;
                if (qwn_is_stop_token(&target->cfg, draft_tokens[i]) || generated >= max_new_tokens) {
                    hit_stop = 1;
                    break;
                }
            } else {
                ctx->counters.rejected_tokens++;
                next_tok = target_choice;
                break;
            }
        }
        ctx->counters.committed_tokens += (uint64_t)(accepted + 1);
        spec_adapt_record(ctx, k, accepted, verify_ms);

        if (accepted >= 2 && prefix_hash != 0ULL) {
            float dummy_probs[QWN_SPEC_MAX_GAMMA];
            for (int i = 0; i < accepted && i < QWN_SPEC_MAX_GAMMA; i++) dummy_probs[i] = 1.0f;
            qwn_speculative_cache_insert(&ctx->pattern_cache, prefix_hash,
                                         draft_tokens, dummy_probs, accepted);
        }

        if (hit_stop || accepted < k) {
            double rb_start = spec_now();
            if (use_cuda_spec) {
                if (target->qwn_cuda.resident_checkpoint_restore(
                        &target->qwn_cuda.context, &target->qwn_cuda.resident,
                        (uint32_t)(accepted + 1)) != QWN_CUDA_STATUS_OK)
                    return -1;
                target->position = (int)gpu_cp_pos + accepted + 1;
            } else {
                if (qwn_decoder_checkpoint_restore_prefix(target, &ctx->verify_cp,
                                                          ctx->verify_replay,
                                                          accepted + 1) != 0)
                    return -1;
            }
            ctx->counters.rollback_ms += (spec_now() - rb_start) * 1000.0;
            if (hit_stop) break;
            cur_tok = next_tok;
        } else {
            ctx->counters.bonus_tokens++;
            cur_tok = use_cuda_spec
                ? (int)gpu_verify_next[k]
                : spec_argmax_logits(ctx->verify_logits + (size_t)k * (size_t)vocab, vocab);
        }
    }
    if (use_cuda_spec) {
        target->runtime_metrics.cuda_matmul_count = spec_telem.gpu_matmul_count;
        target->runtime_metrics.gpu_projection_count = spec_telem.gpu_projection_count;
        target->runtime_metrics.gpu_kernel_launch_count = spec_telem.gpu_kernel_launch_count;
        target->runtime_metrics.kv_cache_kernel_count = spec_telem.kv_cache_kernel_count;
    }

    double finished = spec_now();
    target->generation_metrics.generated_tokens = generated;
    target->generation_metrics.first_token_ms = first_token_at > 0.0
        ? (first_token_at - request_started) * 1000.0 : 0.0;
    target->generation_metrics.decode_wall_ms = generated > 0
        ? (finished - decode_started) * 1000.0 : 0.0;
    ctx->total_drafted = (int)ctx->counters.proposed_tokens;
    ctx->total_accepted = (int)ctx->counters.accepted_tokens;
    ctx->counters.acceptance_rate = ctx->counters.proposed_tokens > 0
        ? (double)ctx->counters.accepted_tokens / (double)ctx->counters.proposed_tokens : 0.0;
    ctx->counters.effective_tokens_per_target_pass = ctx->counters.target_passes > 0
        ? (double)ctx->counters.committed_tokens / (double)ctx->counters.target_passes : 0.0;
    snprintf(ctx->counters.status, sizeof(ctx->counters.status), "SELF_NGRAM_COMPLETED");
    qwn_decoder_refresh_runtime_metrics(target);
    return generated;
}

int qwn_speculative_generate_resumed(QwnSpecContext *ctx, const int *prompt,
                                     int prompt_count, int max_new_tokens,
                                     float temperature, float top_p,
                                     int resume_reused,
                                     void (*callback)(const char *, int, void *),
                                     void *opaque) {
    if (ctx && ctx->self_ngram)
        return spec_self_generate(ctx, prompt, prompt_count, max_new_tokens,
                                  temperature, top_p, resume_reused, callback, opaque);
    return qwn_speculative_generate(ctx, prompt, prompt_count, max_new_tokens,
                                    temperature, top_p, callback, opaque);
}

int qwn_speculative_generate(QwnSpecContext *ctx, const int *prompt,
                             int prompt_count, int max_new_tokens,
                             float temperature, float top_p,
                             void (*callback)(const char *, int, void *),
                             void *opaque) {
    if (ctx && ctx->self_ngram)
        return spec_self_generate(ctx, prompt, prompt_count, max_new_tokens,
                                  temperature, top_p, 0, callback, opaque);
    if (ctx && ctx->native_mtp)
        return spec_mtp_generate(ctx, prompt, prompt_count, max_new_tokens,
                                 temperature, top_p, callback, opaque);
    if (!ctx || !ctx->target || !ctx->draft || !prompt || prompt_count <= 0 ||
        max_new_tokens <= 0 || top_p <= 0.0f || top_p > 1.0f)
        return QWN_SPEC_INVALID_ARGUMENT;
    /* Top-p truncation must be applied identically to both distributions.
     * Until the shared sampler contract is exposed, fail closed. */
    if (top_p < 0.999999f) return QWN_SPEC_REQUIRES_COMPATIBLE_DRAFT_MODEL;
    ctx->temperature = temperature;
    ctx->top_p = top_p;
    ctx->history_count = 0;
    const float *target_logits = NULL, *draft_logits = NULL;
    for (int i = 0; i < prompt_count; i++) {
        if (spec_append_history(ctx, prompt[i]) != QWN_SPEC_OK ||
            qwn_decoder_forward(ctx->target, prompt[i], &target_logits) != 0 ||
            qwn_decoder_forward(ctx->draft, prompt[i], &draft_logits) != 0)
            return QWN_SPEC_CONTEXT_LIMIT;
    }
    int generated = 0;
    int draft_tokens[QWN_SPEC_MAX_GAMMA];
    int accepted_tokens[QWN_SPEC_MAX_GAMMA + 1];
    while (generated < max_new_tokens) {
        int lookahead = ctx->gamma < max_new_tokens - generated ?
                        ctx->gamma : max_new_tokens - generated;
        int vocab = ctx->target->cfg.vocab;
        float *draft_all = ctx->draft_all;
        float *draft_probs = ctx->draft_probs;
        float *target_probs = ctx->target_probs;
        double draft_start = spec_now();
        for (int k = 0; k < lookahead; k++) {
            spec_softmax(draft_logits, draft_all + (size_t)k * (size_t)vocab,
                         vocab, temperature);
            memcpy(draft_probs, draft_all + (size_t)k * (size_t)vocab,
                   (size_t)vocab * sizeof(float));
            draft_tokens[k] = spec_sample(ctx, draft_probs, vocab);
            ctx->counters.proposed_tokens++;
            if (qwn_decoder_forward(ctx->draft, draft_tokens[k], &draft_logits) != 0) {
                return -1;
            }
        }
        ctx->counters.draft_ms += (spec_now() - draft_start) * 1000.0;
        double verify_start = spec_now();
        int accepted = 0, rejected = 0;
        for (int k = 0; k < lookahead; k++) {
            spec_softmax(target_logits, target_probs, vocab, temperature);
            float p = target_probs[draft_tokens[k]];
            float q = draft_all[(size_t)k * (size_t)vocab + draft_tokens[k]];
            float accept_probability = q > 0.0f ? fminf(1.0f, p / q) :
                                       (p > 0.0f ? 1.0f : 0.0f);
            if (spec_random(ctx) <= accept_probability) {
                accepted_tokens[accepted++] = draft_tokens[k];
                ctx->counters.accepted_tokens++;
                ctx->counters.committed_tokens++;
                if (spec_append_history(ctx, draft_tokens[k]) != QWN_SPEC_OK ||
                    qwn_decoder_forward(ctx->target, draft_tokens[k], &target_logits) != 0) {
                    return -1;
                }
            } else {
                rejected = 1;
                ctx->counters.rejected_tokens++;
                double correction_start = spec_now();
                float residual_sum = 0.0f;
                for (int v = 0; v < vocab; v++) {
                    float qv = draft_all[(size_t)k * (size_t)vocab + v];
                    target_probs[v] = fmaxf(0.0f, target_probs[v] - qv);
                    residual_sum += target_probs[v];
                }
                if (residual_sum <= 0.0f) {
                    memset(target_probs, 0, (size_t)vocab * sizeof(float));
                    memcpy(target_probs, draft_all + (size_t)k * (size_t)vocab,
                           (size_t)vocab * sizeof(float));
                } else {
                    for (int v = 0; v < vocab; v++) target_probs[v] /= residual_sum;
                }
                int correction = spec_sample(ctx, target_probs, vocab);
                ctx->counters.correction_sampling_ms +=
                    (spec_now() - correction_start) * 1000.0;
                accepted_tokens[accepted++] = correction;
                ctx->counters.bonus_tokens++;
                ctx->counters.committed_tokens++;
                if (spec_append_history(ctx, correction) != QWN_SPEC_OK ||
                    qwn_decoder_forward(ctx->target, correction, &target_logits) != 0) {
                    return -1;
                }
                break;
            }
        }
        ctx->counters.target_passes++;
        ctx->counters.verification_ms += (spec_now() - verify_start) * 1000.0;
        if (rejected) {
            double rollback_start = spec_now();
            if (spec_replay(ctx->draft, ctx->history, ctx->history_count,
                            &draft_logits) != 0) {
                    return -1;
            }
            ctx->counters.rollback_ms += (spec_now() - rollback_start) * 1000.0;
        }
        /* If every proposal was accepted, sample the target's next-token
         * distribution as the standard speculative bonus token.  The token
         * is committed to both models so their KV positions stay aligned. */
        if (!rejected && accepted == lookahead &&
            generated + accepted < max_new_tokens) {
            spec_softmax(target_logits, target_probs, vocab, temperature);
            const int bonus = spec_sample(ctx, target_probs, vocab);
            accepted_tokens[accepted++] = bonus;
            ctx->counters.bonus_tokens++;
            ctx->counters.committed_tokens++;
            if (spec_append_history(ctx, bonus) != QWN_SPEC_OK ||
                qwn_decoder_forward(ctx->target, bonus, &target_logits) != 0 ||
                qwn_decoder_forward(ctx->draft, bonus, &draft_logits) != 0) {
                return -1;
            }
        }
        for (int i = 0; i < accepted && generated < max_new_tokens; i++) {
            int token = accepted_tokens[i];
            if (qwn_is_stop_token(&ctx->target->cfg, token)) {
                return generated;
            }
            generated++;
            spec_emit(ctx->target, token, callback, opaque);
        }
    }
    ctx->total_drafted = (int)ctx->counters.proposed_tokens;
    ctx->total_accepted = (int)ctx->counters.accepted_tokens;
    ctx->counters.acceptance_rate = ctx->counters.proposed_tokens > 0 ?
        (double)ctx->counters.accepted_tokens / (double)ctx->counters.proposed_tokens : 0.0;
    ctx->counters.effective_tokens_per_target_pass =
        ctx->counters.target_passes > 0
            ? (double)ctx->counters.committed_tokens /
                  (double)ctx->counters.target_passes
            : 0.0;
    return generated;
}

float qwn_speculative_acceptance_rate(const QwnSpecContext *ctx) {
    return ctx ? (float)ctx->counters.acceptance_rate : 0.0f;
}

const QwnSpecCounters *qwn_speculative_counters(const QwnSpecContext *ctx) {
    return ctx ? &ctx->counters : NULL;
}
