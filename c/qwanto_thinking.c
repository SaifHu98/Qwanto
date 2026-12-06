#include "qwanto_thinking.h"
#include "qwanto_decode.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* -------------------------------------------------------------------------
 * Default Configurations
 * ------------------------------------------------------------------------- */
QwnThinkingConfig qwn_thinking_default_config(QwnThinkingLevel level) {
    QwnThinkingConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.level = level;
    cfg.temp_threshold = 1.0f;
    cfg.last_exit_layer = -1;
    cfg.last_confidence = 0.0f;

    switch (level) {
        case QWN_THINK_LOW:
            cfg.early_exit_threshold = 0;
            cfg.max_speculative_tokens = 0;
            cfg.use_turboquant = 0;
            cfg.n_layers_max = 0;
            break;
        case QWN_THINK_NONE:
            cfg.early_exit_threshold = 0;
            cfg.max_speculative_tokens = 0;
            cfg.use_turboquant = 0;
            cfg.n_layers_max = 0;
            break;

        case QWN_THINK_MEDIUM:
            cfg.early_exit_threshold = 80;
            cfg.max_speculative_tokens = 3;
            cfg.use_turboquant = 1;
            cfg.n_layers_max = 999;
            break;

        case QWN_THINK_HIGH:
        default:
            cfg.level = QWN_THINK_HIGH;
            cfg.early_exit_threshold = 100;
            cfg.max_speculative_tokens = 10;
            cfg.use_turboquant = 1;
            cfg.n_layers_max = 999;
            break;
    }
    return cfg;
}

QwnThinkingLevel qwn_thinking_parse_level(const char *name) {
    if (!name || !*name) return QWN_THINK_MEDIUM;
    if (strcmp(name, "none") == 0 || strcmp(name, "3") == 0) {
        return QWN_THINK_NONE;
    }
    if (strcmp(name, "low") == 0 || strcmp(name, "fast") == 0 || strcmp(name, "0") == 0) {
        return QWN_THINK_LOW;
    }
    if (strcmp(name, "high") == 0 || strcmp(name, "deep") == 0 || strcmp(name, "cot") == 0 || strcmp(name, "2") == 0) {
        return QWN_THINK_HIGH;
    }
    return QWN_THINK_MEDIUM;
}

const char *qwn_thinking_level_name(QwnThinkingLevel level) {
    switch (level) {
        case QWN_THINK_LOW:    return "low";
        case QWN_THINK_MEDIUM: return "medium";
        case QWN_THINK_HIGH:   return "high";
        case QWN_THINK_NONE:   return "none";
        default:               return "unknown";
    }
}

/* -------------------------------------------------------------------------
 * Mathematical Confidence Estimation
 * ------------------------------------------------------------------------- */
float qwn_thinking_compute_confidence(const float *logits, int vocab, float temp) {
    if (!logits || vocab <= 0) return 0.0f;
    if (temp <= 0.0f) temp = 1.0f;

    /* Find top-1 and top-2 logits */
    float max1 = -1e30f;
    float max2 = -1e30f;
    int idx1 = -1;

    for (int i = 0; i < vocab; i++) {
        float val = logits[i];
        if (val > max1) {
            max2 = max1;
            max1 = val;
            idx1 = i;
        } else if (val > max2) {
            max2 = val;
        }
    }

    if (idx1 < 0) return 0.0f;

    /* Scaled Softmax probability calculation */
    float sum_exp = 0.0f;
    float top1_exp = 1.0f; /* exp((max1 - max1)/T) */
    float inv_temp = 1.0f / temp;

    for (int i = 0; i < vocab; i++) {
        float diff = (logits[i] - max1) * inv_temp;
        if (diff > -16.0f) {
            sum_exp += expf(diff);
        }
    }

    if (sum_exp <= 0.0f) return 0.0f;
    float p_top1 = top1_exp / sum_exp;
    float p_top2 = (max2 > -1e20f) ? (expf((max2 - max1) * inv_temp) / sum_exp) : 0.0f;

    /* Margin confidence combining top probability and separation from runner-up */
    float margin = p_top1 - p_top2;
    float confidence = p_top1 * 0.7f + margin * 0.3f;
    if (confidence < 0.0f) confidence = 0.0f;
    if (confidence > 1.0f) confidence = 1.0f;
    return confidence;
}

int qwn_decoder_generate_thinking_resumed(
    QwnDecoder *d,
    const int *prompt,
    int prompt_count,
    int resume_reused,
    int max_new_tokens,
    float temperature,
    float top_p,
    QwnThinkingConfig *config,
    void *anchor,
    void (*callback)(const char *chunk, int len, void *opaque),
    void *opaque
) {
    if (!d) return -1;
    d->pending_resume_offset = resume_reused > 0 ? resume_reused : 0;
    d->pending_anchor = anchor;
    int rc = qwn_decoder_generate_thinking(d, prompt, prompt_count, max_new_tokens,
                                           temperature, top_p, config, callback, opaque);
    d->pending_resume_offset = 0;
    d->pending_anchor = NULL;
    return rc;
}

/* -------------------------------------------------------------------------
 * Generation Dispatcher
 * ------------------------------------------------------------------------- */
int qwn_decoder_generate_thinking(
    QwnDecoder *d,
    const int *prompt,
    int prompt_count,
    int max_new_tokens,
    float temperature,
    float top_p,
    QwnThinkingConfig *config,
    void (*callback)(const char *chunk, int len, void *opaque),
    void *opaque
) {
    if (!d || !prompt || prompt_count <= 0 || max_new_tokens <= 0) return -1;
    QwnThinkingConfig default_cfg;
    if (!config) {
        default_cfg = qwn_thinking_default_config(QWN_THINK_MEDIUM);
        config = &default_cfg;
    }
    if (config->level == QWN_THINK_LOW) {
        return -1;
    }

    const float *logits = NULL;
    if (d->qwn_cuda.resident_active && d->qwn_cuda.resident_prefill &&
        d->qwn_cuda.resident_forward_greedy &&
        temperature <= 0.0f &&
        prompt_count > 0 && d->position + prompt_count <= d->cfg.max_ctx) {
        uint32_t max_layers = (uint32_t)d->cfg.layers;
        int32_t cp1 = -1, cp2 = -1;
        float threshold = (float)config->early_exit_threshold / 100.0f;
        float think_temp = config->temp_threshold > 0.0f ? config->temp_threshold : 1.0f;
        if (config->level == QWN_THINK_MEDIUM && d->cfg.layers >= 4) {
            cp1 = d->cfg.layers / 2;
            cp2 = (d->cfg.layers * 3) / 4;
        }
        int32_t token = -1;
        QwnCudaTelemetry telemetry;
        memset(&telemetry, 0, sizeof(telemetry));
        qwn_cuda_abi_header_init(&telemetry.header, (uint32_t)sizeof(telemetry));
        double request_started = qwn_decode_wall_seconds();
        double prefill_started = request_started;
        memset(&d->generation_metrics, 0, sizeof(d->generation_metrics));
        d->generation_metrics.prompt_tokens = prompt_count;
        if (d->qwn_cuda.resident_prefill(
                &d->qwn_cuda.context, &d->qwn_cuda.resident,
                (const int32_t *)prompt, (uint32_t)prompt_count, max_layers,
                0, NULL, &token, &telemetry) != QWN_CUDA_STATUS_OK)
            return -1;
        d->position += prompt_count;
        d->runtime_metrics.prefill_batch_calls++;
        d->runtime_metrics.prefill_batch_tokens += (uint64_t)prompt_count;
        d->runtime_metrics.prefill_batch_size = d->prefill_batch > 1 ? d->prefill_batch : 64;
        snprintf(d->runtime_metrics.prefill_batch_mode,
                 sizeof(d->runtime_metrics.prefill_batch_mode), "cuda-resident");
        d->runtime_metrics.final_lm_head_calls++;
        double decode_started = qwn_decode_wall_seconds();
        d->generation_metrics.prefill_ms = (decode_started - prefill_started) * 1000.0;
        int generated = 0;
        double first_token_at = 0.0;
        for (int step = 0; step < max_new_tokens; step++) {
            if (qwn_is_stop_token(&d->cfg, token)) break;
            if (first_token_at == 0.0) first_token_at = qwn_decode_wall_seconds();
            if (callback) {
                char text[512];
                int n = tok_decode(&d->tokenizer, &token, 1, text, sizeof(text) - 1);
                if (n > 0) callback(text, n, opaque);
            }
            generated++;
            if (d->position >= d->cfg.max_ctx) break;
            int32_t exit_layer = (int32_t)max_layers - 1;
            float conf = 0.0f;
            if (d->qwn_cuda.resident_forward_greedy(
                    &d->qwn_cuda.context, &d->qwn_cuda.resident,
                    token, max_layers, cp1, cp2, threshold, think_temp,
                    &token, &exit_layer, &conf, &telemetry) != QWN_CUDA_STATUS_OK)
                return -1;
            d->position++;
            d->runtime_metrics.final_lm_head_calls++;
            config->last_exit_layer = exit_layer;
            config->last_confidence = conf;
            if (cp1 >= 0 || cp2 >= 0) d->runtime_metrics.early_exit_decisions++;
            if (exit_layer + 1 < d->cfg.layers) {
                int skipped = d->cfg.layers - (exit_layer + 1);
                d->runtime_metrics.layers_skipped += (uint64_t)skipped;
                d->runtime_metrics.tokens_saved += (uint64_t)skipped;
            }
        }
        double finished = qwn_decode_wall_seconds();
        d->generation_metrics.generated_tokens = generated;
        d->generation_metrics.first_token_ms = first_token_at > 0.0 ?
            (first_token_at - request_started) * 1000.0 : 0.0;
        d->generation_metrics.decode_wall_ms = generated > 0 ?
            (finished - decode_started) * 1000.0 : 0.0;
        if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
            d->startup_started_seconds > 0.0)
            d->startup_metrics.first_real_forward_ms =
                (finished - d->startup_started_seconds) * 1000.0;
        d->runtime_metrics.cuda_matmul_count = telemetry.gpu_matmul_count;
        d->runtime_metrics.gpu_kernel_launch_count = telemetry.gpu_kernel_launch_count;
        d->runtime_metrics.gpu_projection_count = telemetry.gpu_projection_count;
        d->runtime_metrics.cuda_resident_bytes = (size_t)telemetry.gpu_resident_bytes;
        d->runtime_metrics.kv_cache_allocated_bytes = telemetry.kv_cache_resident_bytes;
        d->runtime_metrics.kv_cache_kernel_count = telemetry.kv_cache_kernel_count;
        d->runtime_metrics.kv_cache_active = 1;
        snprintf(d->runtime_metrics.kv_cache_mode_actual,
                 sizeof(d->runtime_metrics.kv_cache_mode_actual), "fp16");
        snprintf(d->runtime_metrics.kv_cache_kernel,
                 sizeof(d->runtime_metrics.kv_cache_kernel), "%s",
                 telemetry.kv_cache_kernel_type);
        snprintf(d->runtime_metrics.cuda_kernel_type,
                 sizeof(d->runtime_metrics.cuda_kernel_type), "%s",
                 telemetry.kernel_type);
        snprintf(d->runtime_metrics.backend, sizeof(d->runtime_metrics.backend), "cuda");
        snprintf(d->runtime_metrics.kernel, sizeof(d->runtime_metrics.kernel), "%s",
                 telemetry.kernel_type);
        qwn_decoder_refresh_runtime_metrics(d);
        return generated;
    }

    /* Prompt ingestion: chunked when the CPU/paged-FP16 path allows it; the
     * per-token confidence/early-exit decisions are applied inside. */
    double request_started = qwn_decode_wall_seconds();
    double prefill_started = request_started;
    memset(&d->generation_metrics, 0, sizeof(d->generation_metrics));
    d->generation_metrics.prompt_tokens = prompt_count;
    if (qwn_decoder_prefill_thinking(d, prompt, prompt_count, config) != 0)
        return -1;
    logits = d->logits;
    double decode_started = qwn_decode_wall_seconds();
    d->generation_metrics.prefill_ms = (decode_started - prefill_started) * 1000.0;

    int generated = 0;
    double first_token_at = 0.0;
    for (int step = 0; step < max_new_tokens; step++) {
        /* Greedy sampling when temperature <= 0; temperature/top_p sampling otherwise */
        int token = -1;
        if (temperature <= 0.0f) {
            /* Greedy argmax */
            int best = 0;
            float max_val = logits[0];
            for (int i = 1; i < d->cfg.vocab; i++) {
                if (logits[i] > max_val) {
                    max_val = logits[i];
                    best = i;
                }
            }
            token = best;
        } else {
            /* Full distribution sampling */
            enum { K = 256 };
            float val[K];
            int id[K], n = 0;
            for (int t = 0; t < d->cfg.vocab; t++) {
                float x = logits[t] / temperature;
                int p;
                if (n < K) p = n++;
                else { if (x <= val[K-1]) continue; p = K-1; }
                while (p > 0 && x > val[p-1]) {
                    if (p < K) { val[p] = val[p-1]; id[p] = id[p-1]; }
                    p--;
                }
                val[p] = x; id[p] = t;
            }
            float peak = val[0], sum = 0.0f;
            for (int i = 0; i < n; i++) { val[i] = expf(val[i] - peak); sum += val[i]; }
            if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
            float cutoff = sum * top_p, cumulative = 0.0f;
            int keep = n;
            for (int i = 0; i < n; i++) {
                cumulative += val[i];
                if (cumulative >= cutoff) { keep = i + 1; break; }
            }
            float kept = 0.0f;
            for (int i = 0; i < keep; i++) kept += val[i];
            uint64_t *rng = &d->rng_state;
            *rng ^= *rng >> 12; *rng ^= *rng << 25; *rng ^= *rng >> 27;
            float r = (float)((*rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
            float target = r * kept;
            token = id[keep - 1];
            for (int i = 0; i < keep; i++) {
                target -= val[i];
                if (target <= 0) { token = id[i]; break; }
            }
        }

        if (qwn_is_stop_token(&d->cfg, token)) break;
        if (first_token_at == 0.0) first_token_at = qwn_decode_wall_seconds();

        /* Emit token via callback */
        if (callback) {
            char text[512];
            int n = tok_decode(&d->tokenizer, &token, 1, text, sizeof(text) - 1);
            if (n > 0) callback(text, n, opaque);
        }

        generated++;
        if (qwn_decoder_forward_thinking(d, token, &logits, config) != 0) {
            return -1;
        }
    }
    double finished = qwn_decode_wall_seconds();
    d->generation_metrics.generated_tokens = generated;
    d->generation_metrics.first_token_ms = first_token_at > 0.0 ?
        (first_token_at - request_started) * 1000.0 : 0.0;
    d->generation_metrics.decode_wall_ms = generated > 0 ?
        (finished - decode_started) * 1000.0 : 0.0;
    if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
        d->startup_started_seconds > 0.0)
        d->startup_metrics.first_real_forward_ms =
            (finished - d->startup_started_seconds) * 1000.0;
    return generated;
}
