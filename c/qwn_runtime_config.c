#include "qwn_runtime_config.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <unistd.h>
#else
#include <dirent.h>
#include <unistd.h>
#endif

/* One OpenMP thread per physical core. Logical SMT siblings oversubscribe the
 * memory-bound GEMV loop: strict paired runs (64 tokens, warmup, 3 rotated
 * rounds) measured 4.30-4.57 tok/s at 16 threads vs 3.66-4.21 at 32 on a
 * 16C/32T host, with 16 fastest in every round, so auto-detection must count
 * cores, not threads. */
static int qwn_physical_core_count(void) {
#if defined(_WIN32)
    DWORD length = 0;
    int cores = 0;
    if (GetLogicalProcessorInformation(NULL, &length) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER || length == 0)
        return 0;
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION *info =
        (SYSTEM_LOGICAL_PROCESSOR_INFORMATION *)malloc(length);
    if (!info) return 0;
    if (GetLogicalProcessorInformation(info, &length)) {
        const DWORD entries = length / (DWORD)sizeof(*info);
        for (DWORD i = 0; i < entries; i++)
            if (info[i].Relationship == RelationProcessorCore) cores++;
    }
    free(info);
    return cores;
#elif defined(__APPLE__)
    int cores = 0;
    size_t size = sizeof(cores);
    if (sysctlbyname("hw.physicalcpu", &cores, &size, NULL, 0) != 0) return 0;
    return cores;
#else
    /* Linux: count unique (package, core) pairs exposed by sysfs. */
    enum { MAX_CORES = 4096 };
    int packages[MAX_CORES], core_ids[MAX_CORES];
    int found = 0;
    DIR *dir = opendir("/sys/devices/system/cpu");
    if (dir) {
        struct dirent *entry;
        while ((entry = readdir(dir)) != NULL && found < MAX_CORES) {
            char path[256], buffer[32];
            FILE *file;
            int package_id, core_id;
            if (strncmp(entry->d_name, "cpu", 3) != 0) continue;
            if (entry->d_name[3] < '0' || entry->d_name[3] > '9') continue;
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/%s/topology/core_id", entry->d_name);
            file = fopen(path, "r");
            if (!file) continue;
            if (!fgets(buffer, sizeof(buffer), file)) { fclose(file); continue; }
            fclose(file);
            core_id = atoi(buffer);
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/%s/topology/physical_package_id",
                     entry->d_name);
            file = fopen(path, "r");
            if (!file) continue;
            if (!fgets(buffer, sizeof(buffer), file)) { fclose(file); continue; }
            fclose(file);
            package_id = atoi(buffer);
            int seen = 0;
            for (int i = 0; i < found; i++)
                if (packages[i] == package_id && core_ids[i] == core_id) { seen = 1; break; }
            if (!seen) { packages[found] = package_id; core_ids[found] = core_id; found++; }
        }
        closedir(dir);
    }
    if (found > 0) return found;
    {
        long online = sysconf(_SC_NPROCESSORS_ONLN);
        return online > 0 ? (int)online : 0;
    }
#endif
}

static void set_error(char *error, size_t error_size, const char *message) {
    if (error && error_size) {
        snprintf(error, error_size, "%s", message);
    }
}

void qwn_runtime_config_default(QwnRuntimeConfig *config) {
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->backend = QWN_RUNTIME_BACKEND_AUTO;
    config->gpu_device = -1;
    config->gpu_memory_budget_bytes = 0;
    config->cpu_threads = qwn_physical_core_count();
    config->prefill_batch = 64;
    config->context_size = 4096;
    config->max_tokens = 256;
    config->seed = 0;
    snprintf(config->kv_cache_mode, sizeof(config->kv_cache_mode), "fp16");
    config->kv_cache_mode_typed = QWN_RUNTIME_KV_FP16;
    snprintf(config->quantization, sizeof(config->quantization), "auto");
    snprintf(config->kernel, sizeof(config->kernel), "auto");
    snprintf(config->thinking_mode, sizeof(config->thinking_mode), "medium");
    config->speculative_draft_length = 4;
    config->minimum_acceptance_rate = 0.0f;
    config->adaptive_draft_length = 1;
    config->maximum_rollback = 16;
    config->eval_perplexity = 0;
    config->temperature = 0.0f;
    config->top_p = 1.0f;
    config->temperature_set = 0;
    config->top_p_set = 0;
    config->no_resume = 0;
    config->no_prefetch = 0;
    config->run_probe = 0;
}

const char *qwn_runtime_backend_name(QwnRuntimeBackend backend) {
    switch (backend) {
        case QWN_RUNTIME_BACKEND_CPU: return "cpu";
        case QWN_RUNTIME_BACKEND_CUDA: return "cuda";
        default: return "auto";
    }
}

const char *qwn_runtime_kv_cache_mode_name(QwnRuntimeKvCacheMode mode) {
    switch (mode) {
        case QWN_RUNTIME_KV_Q8: return "q8";
        case QWN_RUNTIME_KV_TURBOQUANT_Q4: return "turboquant-q4";
        case QWN_RUNTIME_KV_TURBOQUANT_PAPER: return "turboquant-paper";
        case QWN_RUNTIME_KV_AUTO: return "auto";
        default: return "fp16";
    }
}

int qwn_runtime_kv_cache_mode_parse(const char *value,
                                    QwnRuntimeKvCacheMode *mode) {
    if (!value || !mode) return -1;
    if (strcmp(value, "fp16") == 0) *mode = QWN_RUNTIME_KV_FP16;
    else if (strcmp(value, "q8") == 0) *mode = QWN_RUNTIME_KV_Q8;
    else if (strcmp(value, "turboquant-q4") == 0 ||
             strcmp(value, "qwn-q4-kv") == 0)
        *mode = QWN_RUNTIME_KV_TURBOQUANT_Q4;
    else if (strcmp(value, "turboquant-paper") == 0)
        *mode = QWN_RUNTIME_KV_TURBOQUANT_PAPER;
    else if (strcmp(value, "auto") == 0) *mode = QWN_RUNTIME_KV_AUTO;
    else return -1;
    return 0;
}

static int parse_positive(const char *value, int *out, const char *name,
                          char *error, size_t error_size) {
    char *end = NULL;
    long parsed;
    if (!value || !*value) {
        snprintf(error, error_size, "%s requires a value", name);
        return -1;
    }
    parsed = strtol(value, &end, 10);
    if (end == value || *end || parsed <= 0 || parsed > 2147483647L) {
        snprintf(error, error_size, "%s must be a positive integer", name);
        return -1;
    }
    *out = (int)parsed;
    return 0;
}

static int is_hex64_str(const char *s) {
    if (!s || !*s) return 0;
    for (size_t i = 0; i < 64; i++) {
        unsigned char c = (unsigned char)s[i];
        int is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!is_hex) return 0;
    }
    return s[64] == '\0';
}

static int parse_nonnegative(const char *value, int *out, const char *name,
                             char *error, size_t error_size) {
    char *end = NULL;
    long parsed;
    if (!value || !*value) {
        snprintf(error, error_size, "%s requires a value", name);
        return -1;
    }
    parsed = strtol(value, &end, 10);
    if (end == value || *end || parsed < 0 || parsed > 2147483647L) {
        snprintf(error, error_size, "%s must be a non-negative integer", name);
        return -1;
    }
    *out = (int)parsed;
    return 0;
}

static int parse_memory_budget_mb(const char *value, uint64_t *out,
                                  char *error, size_t error_size) {
    char *end = NULL;
    unsigned long long parsed;
    if (!value || !*value) {
        snprintf(error, error_size, "--gpu-memory-budget-mb requires a value");
        return -1;
    }
    parsed = strtoull(value, &end, 10);
    if (end == value || *end || parsed == 0 ||
        parsed > UINT64_MAX / (1024ULL * 1024ULL)) {
        snprintf(error, error_size,
                 "--gpu-memory-budget-mb must be a positive integer");
        return -1;
    }
    *out = (uint64_t)parsed * 1024ULL * 1024ULL;
    return 0;
}

static int parse_backend(QwnRuntimeConfig *config, const char *value,
                         char *error, size_t error_size) {
    if (!value) {
        set_error(error, error_size, "--backend requires cpu, cuda, or auto");
        return -1;
    }
    if (strcmp(value, "cpu") == 0) config->backend = QWN_RUNTIME_BACKEND_CPU;
    else if (strcmp(value, "cuda") == 0) config->backend = QWN_RUNTIME_BACKEND_CUDA;
    else if (strcmp(value, "auto") == 0) config->backend = QWN_RUNTIME_BACKEND_AUTO;
    else {
        set_error(error, error_size, "--backend must be cpu, cuda, or auto");
        return -1;
    }
    return 0;
}

int qwn_runtime_config_validate(const QwnRuntimeConfig *config,
                                char *error, size_t error_size) {
    if (!config) {
        set_error(error, error_size, "runtime configuration is missing");
        return -1;
    }
    if (config->gpu_device < -1) {
        set_error(error, error_size, "GPU device index must be -1 or non-negative");
        return -1;
    }
    if (config->cpu_threads < 0 || config->prefill_batch < 0 ||
        config->prefill_batch > 128 || config->context_size <= 0 ||
        config->max_tokens <= 0) {
        set_error(error, error_size, "threads, prefill batch (0..128), context size, and max tokens are invalid");
        return -1;
    }
    if (strcmp(config->kv_cache_mode, "fp16") != 0 &&
        strcmp(config->kv_cache_mode, "q8") != 0 &&
        strcmp(config->kv_cache_mode, "turboquant-q4") != 0 &&
        strcmp(config->kv_cache_mode, "qwn-q4-kv") != 0 &&
        strcmp(config->kv_cache_mode, "turboquant-paper") != 0 &&
        strcmp(config->kv_cache_mode, "auto") != 0) {
        set_error(error, error_size,
                  "kv cache must be fp16, q8, turboquant-q4, turboquant-paper, or auto");
        return -1;
    }
    {
        QwnRuntimeKvCacheMode parsed;
        if (qwn_runtime_kv_cache_mode_parse(config->kv_cache_mode, &parsed) != 0 ||
            parsed != config->kv_cache_mode_typed) {
            /* Callers that construct the struct directly may leave the
             * compatibility string and typed field out of sync.  Reject
             * that ambiguity instead of selecting a different cache. */
            set_error(error, error_size, "typed KV-cache mode does not match kv_cache_mode");
            return -1;
        }
    }
    if (strcmp(config->quantization, "auto") != 0 &&
        strcmp(config->quantization, "q4_0") != 0 &&
        strcmp(config->quantization, "hyper_vsq2") != 0 &&
        strcmp(config->quantization, "fp16") != 0 &&
        strcmp(config->quantization, "fp32") != 0) {
        set_error(error, error_size, "quantization must be auto, q4_0, hyper_vsq2, fp16, or fp32");
        return -1;
    }
    if (strcmp(config->kernel, "auto") != 0 &&
        strcmp(config->kernel, "scalar") != 0 &&
        strcmp(config->kernel, "avx2") != 0 &&
        strcmp(config->kernel, "vnni") != 0) {
        set_error(error, error_size, "kernel must be auto, scalar, avx2, or vnni");
        return -1;
    }
    if (strcmp(config->thinking_mode, "none") != 0 &&
        strcmp(config->thinking_mode, "medium") != 0 &&
        strcmp(config->thinking_mode, "high") != 0) {
        set_error(error, error_size, "thinking mode must be none, medium, or high");
        return -1;
    }
    if (config->expected_sha256[0] != '\0' && !is_hex64_str(config->expected_sha256)) {
        set_error(error, error_size, "--expected-sha256 must be a 64-character hex digest");
        return -1;
    }
    if (config->speculative_draft_length <= 0 || config->speculative_draft_length > 16 ||
        config->maximum_rollback <= 0 || config->maximum_rollback > 1024 ||
        config->minimum_acceptance_rate < 0.0f || config->minimum_acceptance_rate > 1.0f) {
        set_error(error, error_size, "invalid speculative decoding limits");
        return -1;
    }
    if (config->speculative_decoding && config->draft_model[0]) {
        set_error(error, error_size,
                  "native speculative mode uses the model's MTP head and does not accept --draft-model");
        return -1;
    }
    if (config->fused_kernel) {
        set_error(error, error_size, "fused kernels are unsupported");
        return -1;
    }
    if (!isfinite(config->temperature) || config->temperature < 0.0f ||
        !isfinite(config->top_p) || config->top_p < 0.0f || config->top_p > 1.0f) {
        set_error(error, error_size, "temperature must be >= 0 and top-p must be in [0, 1]");
        return -1;
    }
    if (config->backend == QWN_RUNTIME_BACKEND_CUDA && config->gpu_device < 0) {
        /* CUDA auto-selection is valid; -1 means the runtime chooses device 0. */
        return 0;
    }
    return 0;
}

int qwn_runtime_config_parse(QwnRuntimeConfig *config, int argc, char **argv,
                             int start_index, char *error, size_t error_size) {
    int i;
    if (!config) return -1;
    qwn_runtime_config_default(config);
    if (error && error_size) error[0] = '\0';
    for (i = start_index; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--backend") == 0 || strcmp(arg, "--gpu-backend") == 0) {
            if (++i >= argc || parse_backend(config, argv[i], error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--gpu") == 0) {
            config->backend = QWN_RUNTIME_BACKEND_CUDA;
        } else if (strcmp(arg, "--gpu-device") == 0) {
            if (++i >= argc || parse_nonnegative(argv[i], &config->gpu_device, "--gpu-device", error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--gpu-memory-budget-mb") == 0) {
            if (++i >= argc || parse_memory_budget_mb(argv[i],
                                                       &config->gpu_memory_budget_bytes,
                                                       error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--threads") == 0) {
            if (++i >= argc || parse_nonnegative(argv[i], &config->cpu_threads, "--threads", error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--prefill-batch") == 0) {
            if (++i >= argc || parse_nonnegative(argv[i], &config->prefill_batch, "--prefill-batch", error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--ctx-size") == 0) {
            if (++i >= argc || parse_positive(argv[i], &config->context_size, "--ctx-size", error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--max-tokens") == 0) {
            if (++i >= argc || parse_positive(argv[i], &config->max_tokens, "--max-tokens", error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--seed") == 0) {
            if (++i >= argc || parse_nonnegative(argv[i], &config->seed, "--seed", error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--kv-cache") == 0) {
            if (++i >= argc) {
                set_error(error, error_size, "--kv-cache requires a value");
                return -1;
            }
            snprintf(config->kv_cache_mode, sizeof(config->kv_cache_mode), "%s", argv[i]);
            if (qwn_runtime_kv_cache_mode_parse(config->kv_cache_mode,
                                                &config->kv_cache_mode_typed) != 0) {
                set_error(error, error_size, "kv cache must be fp16, q8, turboquant-q4, turboquant-paper, or auto");
                return -1;
            }
        } else if (strcmp(arg, "--quantization") == 0 || strcmp(arg, "--quant") == 0) {
            if (++i >= argc) {
                set_error(error, error_size, "--quantization requires a value");
                return -1;
            }
            snprintf(config->quantization, sizeof(config->quantization), "%s", argv[i]);
        } else if (strcmp(arg, "--kernel") == 0) {
            if (++i >= argc) {
                set_error(error, error_size, "--kernel requires a value");
                return -1;
            }
            snprintf(config->kernel, sizeof(config->kernel), "%s", argv[i]);
        } else if (strcmp(arg, "--thinking") == 0) {
            if (++i >= argc) {
                set_error(error, error_size, "--thinking requires none, medium, or high");
                return -1;
            }
            snprintf(config->thinking_mode, sizeof(config->thinking_mode), "%s", argv[i]);
        } else if (strcmp(arg, "--expected-sha256") == 0 || strcmp(arg, "--sha256") == 0) {
            if (++i >= argc) {
                set_error(error, error_size, "--expected-sha256 requires a 64-character hex digest");
                return -1;
            }
            snprintf(config->expected_sha256, sizeof(config->expected_sha256), "%s", argv[i]);
        } else if (strcmp(arg, "--register-model") == 0) {
            config->register_model = 1;
        } else if (strcmp(arg, "--draft-model") == 0) {
            if (++i >= argc) {
                set_error(error, error_size, "--draft-model requires a validated .qwn path");
                return -1;
            }
            snprintf(config->draft_model, sizeof(config->draft_model), "%s", argv[i]);
        } else if (strcmp(arg, "--draft-length") == 0) {
            if (++i >= argc || parse_positive(argv[i], &config->speculative_draft_length,
                                               "--draft-length", error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--min-acceptance-rate") == 0) {
            if (++i >= argc) { set_error(error, error_size, "--min-acceptance-rate requires a value"); return -1; }
            config->minimum_acceptance_rate = (float)strtod(argv[i], NULL);
        } else if (strcmp(arg, "--maximum-rollback") == 0) {
            if (++i >= argc || parse_positive(argv[i], &config->maximum_rollback,
                                               "--maximum-rollback", error, error_size) != 0) return -1;
        } else if (strcmp(arg, "--no-adaptive-draft-length") == 0) {
            config->adaptive_draft_length = 0;
        } else if (strcmp(arg, "--no-resume") == 0) {
            config->no_resume = 1;
        } else if (strcmp(arg, "--no-prefetch") == 0) {
            config->no_prefetch = 1;
        } else if (strcmp(arg, "--probe") == 0) {
            config->run_probe = 1;
        } else if (strcmp(arg, "--ppl") == 0 || strcmp(arg, "--eval-ppl") == 0) {
            config->eval_perplexity = 1;
        } else if (strcmp(arg, "--temp") == 0 || strcmp(arg, "--temperature") == 0) {
            if (++i >= argc) { set_error(error, error_size, "--temp requires a value"); return -1; }
            char *end = NULL;
            config->temperature = strtof(argv[i], &end);
            if (end == argv[i] || *end) { set_error(error, error_size, "--temp must be a number"); return -1; }
            config->temperature_set = 1;
        } else if (strcmp(arg, "--top-p") == 0) {
            if (++i >= argc) { set_error(error, error_size, "--top-p requires a value"); return -1; }
            char *end = NULL;
            config->top_p = strtof(argv[i], &end);
            if (end == argv[i] || *end) { set_error(error, error_size, "--top-p must be a number"); return -1; }
            config->top_p_set = 1;
        } else if (strcmp(arg, "--speculative") == 0 || strcmp(arg, "--saguro") == 0 ||
                   strcmp(arg, "--fused") == 0 || strcmp(arg, "--auto-tune") == 0) {
            if (strcmp(arg, "--speculative") == 0) {
                config->speculative_decoding = 1;
                snprintf(config->thinking_mode, sizeof(config->thinking_mode), "none");
            }
            else {
                snprintf(error, error_size, "%s is unsupported by the native decoder", arg);
                return -1;
            }
        } else if (strcmp(arg, "--saguro-draft") == 0 || strcmp(arg, "--saguro-tier") == 0) {
            snprintf(error, error_size, "%s is unsupported by the native decoder", arg);
            return -1;
        } else if (strcmp(arg, "--no-verify") == 0 || strcmp(arg, "--skip-sha256") == 0 ||
                   strcmp(arg, "--skip-integrity") == 0 || strcmp(arg, "--bypass-sha256") == 0 ||
                   strcmp(arg, "--allow-unverified") == 0) {
            snprintf(error, error_size, "cannot bypass model integrity verification via %s", arg);
            return -1;
        }
    }
    return qwn_runtime_config_validate(config, error, error_size);
}
