#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "qwanto_decode.h"
#include "qwanto_gpu.h"
#include "qwn_speculative.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#define qwn_process_id() ((unsigned long)GetCurrentProcessId())
#else
#include <unistd.h>
#define qwn_process_id() ((unsigned long)getpid())
#endif

#ifndef QWN_BUILD_OPT_FLAGS
#define QWN_BUILD_OPT_FLAGS Unavailable
#endif

#define QWN_STR_IMPL(...) #__VA_ARGS__
#define QWN_STR(...) QWN_STR_IMPL(__VA_ARGS__)

static void emit(const char *s,int n,void *opaque){(void)opaque;fwrite(s,1,(size_t)n,stdout);fflush(stdout);}
static double wall_seconds(void);
static const char *g_executable_path = NULL;

static int qwn_stderr_tty(void) {
    if (getenv("NO_COLOR")) return 0;
#ifdef _WIN32
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(STDERR_FILENO) != 0;
#endif
}

typedef struct {
    double started;
    double first_token;
    int callbacks;
} TimedOutput;

static void emit_timed(const char *s, int n, void *opaque) {
    TimedOutput *timed = (TimedOutput *)opaque;
    if (timed->first_token == 0.0) timed->first_token = wall_seconds();
    timed->callbacks++;
    emit(s, n, NULL);
}

static double wall_seconds(void) {
#ifdef _WIN32
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return (double)clock() / CLOCKS_PER_SEC;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
}

static void print_build_info(const QwnRuntimeConfig *config) {
    const char *compiler = "unknown";
    const char *compiler_version = "Unavailable";
#if defined(__clang__)
    compiler = "clang";
    compiler_version = QWN_STR(__clang_major__) "." QWN_STR(__clang_minor__) "." QWN_STR(__clang_patchlevel__);
#elif defined(__GNUC__)
    compiler = "gcc";
    compiler_version = QWN_STR(__GNUC__) "." QWN_STR(__GNUC_MINOR__) "." QWN_STR(__GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
    compiler = "msvc";
    compiler_version = QWN_STR(_MSC_VER);
#endif
    const QwnRuntimeConfig default_config = {0};
    if (!config) config = &default_config;
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    char binary_sha256[65] = "Unavailable";
    if (!g_executable_path || qwn_sha256_file_hex(g_executable_path, binary_sha256) != 0)
        snprintf(binary_sha256, sizeof(binary_sha256), "Unavailable");
    int runtime_loaded = 0;
#if defined(_OPENMP)
    if (config->cpu_threads > 0) omp_set_num_threads(config->cpu_threads);
    runtime_loaded = omp_get_max_threads() > 0;
#endif
    fprintf(stderr, "qwnrun build: compiler=%s compiler_version=%s "
            "optimization_flags=%s openmp_enabled=%s openmp_runtime_loaded=%s "
            "openmp_version=%s omp_max_threads=%d requested_threads=%d "
             "active_threads=Unavailable actual_executed_kernel=Unavailable "
             "preferred_kernel_candidate=%s "
             "delayed_reduction_compiled=true delayed_reduction_executed=false "
             "compiled_kernels=avx2:%s,vnni:%s "
            "detected_cpu_features=avx2:%s,f16c:%s,fma:%s,vnni:%s,avx512f:%s "
            "binary_sha256=%s "
            "model_dtype=Unavailable backend_requested=%s backend_actual=Unavailable "
             "gpu_kernel_coverage=versioned-qwn-cuda-abi-source-runtime-dll-check-required gpu_matmul_count=0 "
            "cpu_fallback_count=0 pid=%lu\n",
            compiler, compiler_version, QWN_STR(QWN_BUILD_OPT_FLAGS),
#if defined(_OPENMP)
            "true", runtime_loaded ? "true" : "false", QWN_STR(_OPENMP),
            omp_get_max_threads(),
#else
            "false", "false", "Unavailable", 1,
#endif
            config->cpu_threads, qwn_cpu_kernel_name(),
            qwn_cpu_avx2_kernel_compiled() ? "true" : "false",
            qwn_cpu_vnni_kernel_compiled() ? "true" : "false",
            cpu->has_avx2 ? "true" : "false", cpu->has_f16c ? "true" : "false",
            cpu->has_fma ? "true" : "false", cpu->has_vnni ? "true" : "false",
            cpu->has_avx512f ? "true" : "false",
            binary_sha256,
            qwn_runtime_backend_name(config->backend), qwn_process_id());
}

static void print_build_info_json(const QwnRuntimeConfig *config) {
    const char *compiler = "unknown";
    const char *compiler_version = "Unavailable";
#if defined(__clang__)
    compiler = "clang";
    compiler_version = QWN_STR(__clang_major__) "." QWN_STR(__clang_minor__) "." QWN_STR(__clang_patchlevel__);
#elif defined(__GNUC__)
    compiler = "gcc";
    compiler_version = QWN_STR(__GNUC__) "." QWN_STR(__GNUC_MINOR__) "." QWN_STR(__GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
    compiler = "msvc";
    compiler_version = QWN_STR(_MSC_VER);
#endif
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    char binary_sha256[65] = "Unavailable";
    if (!g_executable_path || qwn_sha256_file_hex(g_executable_path, binary_sha256) != 0)
        snprintf(binary_sha256, sizeof(binary_sha256), "Unavailable");
    int runtime_loaded = 0;
#if defined(_OPENMP)
    if (config && config->cpu_threads > 0) omp_set_num_threads(config->cpu_threads);
    runtime_loaded = omp_get_max_threads() > 0;
#endif
    const QwnRuntimeConfig *cfg = config;
    QwnRuntimeConfig default_config;
    if (!cfg) { qwn_runtime_config_default(&default_config); cfg = &default_config; }
    printf("{\"compiler\":\"%s\",\"compiler_version\":\"%s\","
           "\"optimization_flags\":\"%s\",\"openmp_compiled\":%s,"
           "\"openmp_runtime_loaded\":%s,\"openmp_version\":\"%s\","
           "\"requested_threads\":%d,\"active_threads\":\"Unavailable\","
           "\"cpu_features\":{\"avx2\":%s,\"f16c\":%s,\"fma\":%s,\"vnni\":%s,\"avx512f\":%s},"
           "\"binary_avx2_kernel\":%s,\"binary_vnni_kernel\":%s,"
           "\"compiled_kernels\":{\"avx2\":%s,\"vnni\":%s},"
           "\"detected_cpu_features\":{\"avx2\":%s,\"f16c\":%s,\"fma\":%s,\"vnni\":%s,\"avx512f\":%s},"
           "\"preferred_kernel_candidate\":\"%s\","
           "\"delayed_reduction_compiled\":true,\"delayed_reduction_executed\":false,"
           "\"actual_executed_kernel\":\"Unavailable\","
           "\"selected_isa_kernel\":\"Unavailable\",\"binary_sha256\":\"%s\","
           "\"backend_requested\":\"%s\",\"backend_actual\":\"Unavailable\","
           "\"gpu_matmul_count\":0,\"cpu_fallback_count\":0,"
           "\"gpu_kernel_coverage\":\"versioned-qwn-cuda-abi-source-runtime-dll-check-required\","
           "\"model_dtype\":\"Unavailable\",\"thinking_mode\":\"%s\","
           "\"kv_cache_mode\":\"%s\",\"quantization\":\"%s\",\"kernel_requested\":\"%s\","
           "\"pid\":%lu}\n",
           compiler, compiler_version, QWN_STR(QWN_BUILD_OPT_FLAGS),
#if defined(_OPENMP)
           "true", runtime_loaded ? "true" : "false", QWN_STR(_OPENMP),
#else
           "false", "false", "Unavailable",
#endif
           cfg->cpu_threads,
           cpu->has_avx2 ? "true" : "false", cpu->has_f16c ? "true" : "false",
           cpu->has_fma ? "true" : "false", cpu->has_vnni ? "true" : "false",
           cpu->has_avx512f ? "true" : "false",
           qwn_cpu_avx2_kernel_compiled() ? "true" : "false",
           qwn_cpu_vnni_kernel_compiled() ? "true" : "false",
           qwn_cpu_avx2_kernel_compiled() ? "true" : "false",
           qwn_cpu_vnni_kernel_compiled() ? "true" : "false",
           cpu->has_avx2 ? "true" : "false", cpu->has_f16c ? "true" : "false",
           cpu->has_fma ? "true" : "false", cpu->has_vnni ? "true" : "false",
           cpu->has_avx512f ? "true" : "false",
           qwn_cpu_kernel_name(), binary_sha256,
           qwn_runtime_backend_name(cfg->backend), cfg->thinking_mode,
           cfg->kv_cache_mode, cfg->quantization, cfg->kernel, qwn_process_id());
    fflush(stdout);
}

static void print_runtime_info(const QwnDecoder *decoder) {
    qwn_decoder_refresh_runtime_metrics((QwnDecoder *)decoder);
    const QwnRuntimeMetrics *metrics = qwn_decoder_metrics(decoder);
    const char *dtype = decoder->embed_weight ? qwn_dtype_name(decoder->embed_weight->dtype) : "Unavailable";
    const char *hot_kernel = metrics && metrics->hypervsq2_matmul_count > 0 ?
                             metrics->kernel : "Unavailable";
    const char *backend_actual = metrics && strcmp(metrics->backend, "cuda-pending") == 0 ?
                                 "Unavailable" : (metrics ? metrics->backend : "Unavailable");
    fprintf(stderr, "qwnrun runtime detail: qwn_cuda_dll_loaded=%s model_dtype=%s "
            "preferred_kernel_candidate=%s actual_executed_kernel=%s "
            "hot_path_isa_kernel=%s "
            "backend_requested=%s backend_actual=%s backend=%s kernel=%s "
            "gpu_matmul_count=%llu cpu_fallback_count=%llu "
            "cuda_f32_gemv_count=%llu cuda_f32_router_gemv_count=%llu gpu_device=%d "
            "cuda_upload_bytes=%llu cuda_resident_bytes=%llu cuda_dll_sha256=%s "
            "requested_threads=%d active_threads=%d openmp_runtime_loaded=%s "
            "hypervsq2_matmul_count=%llu hypervsq2_worker_participations=%llu "
            "hypervsq2_last_active_threads=%d hypervsq2_max_active_threads=%d "
            "activation_sum_precompute_calls=%llu activation_sum_reuse_count=%llu "
            "activation_sum_recompute_count=%llu activation_sum_mode=%s "
             "hypervsq2_logical_weight_bytes=%llu hypervsq2_logical_flops=%llu "
             "hypervsq2_kernel_ms=%.3f swiglu_calls=%llu swiglu_elements=%llu swiglu_ms=%.3f "
             "hypervsq2_reductions_per_row=%d hypervsq2_reduction_mode=%s "
             "delayed_reduction_invocation_count=%llu "
             "row_block_invocation_count=%llu "
             "logical_tensor_visits=%llu logical_repeated_tensor_accesses=%llu "
             "logical_tensors_skipped=%llu logical_embedding_bytes=%llu "
             "logical_attention_bytes=%llu logical_ffn_bytes=%llu "
             "logical_lm_head_bytes=%llu logical_other_weight_bytes=%llu "
             "logical_kv_bytes=%llu logical_activation_bytes=%llu logical_temporary_bytes=%llu "
             "final_lm_head_calls=%llu intermediate_lm_head_calls=%llu "
            "final_lm_head_ms=%.3f intermediate_lm_head_ms=%.3f "
            "early_exit_decisions=%llu layers_skipped=%llu tokens_saved=%llu\n",
            decoder->qwn_cuda.available ? "true" : "false", dtype,
            qwn_cpu_kernel_name(), hot_kernel, hot_kernel,
            qwn_runtime_backend_name(decoder->runtime_config.backend), backend_actual,
            backend_actual,
            metrics ? metrics->kernel : "unknown",
            (unsigned long long)(metrics ? metrics->cuda_matmul_count : 0),
            (unsigned long long)(metrics ? metrics->cpu_fallback_count : 0),
            (unsigned long long)(metrics ? metrics->cuda_f32_gemv_count : 0),
            (unsigned long long)(metrics ? metrics->cuda_f32_router_gemv_count : 0),
            metrics ? metrics->cuda_device : -1,
            (unsigned long long)(metrics ? metrics->cuda_upload_bytes : 0),
            (unsigned long long)(metrics ? metrics->cuda_resident_bytes : 0),
            metrics ? metrics->cuda_dll_hash : "Unavailable",
            metrics ? metrics->requested_cpu_threads : 0,
            metrics ? metrics->active_cpu_threads : 0,
            metrics && metrics->openmp_runtime_loaded ? "true" : "false",
            (unsigned long long)(metrics ? metrics->hypervsq2_matmul_count : 0),
            (unsigned long long)(metrics ? metrics->hypervsq2_worker_participations : 0),
            metrics ? metrics->hypervsq2_last_active_threads : 0,
            metrics ? metrics->hypervsq2_max_active_threads : 0,
            (unsigned long long)(decoder->scratch.activation_sum_precompute_calls),
            (unsigned long long)(decoder->scratch.activation_sum_reuse_count),
            (unsigned long long)(decoder->scratch.activation_sum_recompute_count),
            decoder->scratch.activation_sum_enabled ? "precomputed" : "recomputed",
            (unsigned long long)(metrics ? metrics->hypervsq2_logical_weight_bytes : 0),
            (unsigned long long)(metrics ? metrics->hypervsq2_logical_flops : 0),
            metrics ? metrics->hypervsq2_kernel_ms : 0.0,
            (unsigned long long)(metrics ? metrics->swiglu_calls : 0),
             (unsigned long long)(metrics ? metrics->swiglu_elements : 0),
             metrics ? metrics->swiglu_ms : 0.0,
             metrics ? metrics->hypervsq2_reductions_per_row : 0,
             metrics ? metrics->hypervsq2_reduction_mode : "Unavailable",
             (unsigned long long)(metrics ? metrics->hypervsq2_delayed_reduction_invocation_count : 0),
             (unsigned long long)(metrics ? metrics->hypervsq2_row_block_invocation_count : 0),
             (unsigned long long)(metrics ? metrics->logical_tensor_visits : 0),
             (unsigned long long)(metrics ? metrics->logical_repeated_tensor_accesses : 0),
             (unsigned long long)(metrics ? metrics->logical_tensors_skipped : 0),
             (unsigned long long)(metrics ? metrics->logical_embedding_bytes : 0),
             (unsigned long long)(metrics ? metrics->logical_attention_bytes : 0),
             (unsigned long long)(metrics ? metrics->logical_ffn_bytes : 0),
             (unsigned long long)(metrics ? metrics->logical_lm_head_bytes : 0),
             (unsigned long long)(metrics ? metrics->logical_other_weight_bytes : 0),
             (unsigned long long)(metrics ? metrics->logical_kv_bytes : 0),
             (unsigned long long)(metrics ? metrics->logical_activation_bytes : 0),
             (unsigned long long)(metrics ? metrics->logical_temporary_bytes : 0),
             (unsigned long long)(metrics ? metrics->final_lm_head_calls : 0),
            (unsigned long long)(metrics ? metrics->intermediate_lm_head_calls : 0),
            metrics ? metrics->final_lm_head_ms : 0.0,
            metrics ? metrics->intermediate_lm_head_ms : 0.0,
            (unsigned long long)(metrics ? metrics->early_exit_decisions : 0),
            (unsigned long long)(metrics ? metrics->layers_skipped : 0),
            (unsigned long long)(metrics ? metrics->tokens_saved : 0));
    fprintf(stderr, "qwnrun dispatch detail: reason=%s\n",
            metrics && metrics->dispatch_reason[0] ? metrics->dispatch_reason : "Unavailable");
    const QwnStartupMetrics *startup = qwn_decoder_startup_metrics(decoder);
    if (startup) {
        fprintf(stderr, "qwnrun startup detail: model_load_ms=%.3f file_open_ms=%.3f "
                "mmap_ms=%.3f metadata_parse_ms=%.3f tokenizer_init_ms=%.3f "
                "kv_cache_alloc_ms=%.3f advisory_preload_ms=%.3f "
                "first_tensor_touch_ms=%.3f first_real_forward_ms=%.3f\n",
                startup->model_load_ms, startup->file_open_ms, startup->mmap_ms,
                startup->metadata_parse_ms, startup->tokenizer_init_ms,
                startup->kv_cache_alloc_ms, startup->advisory_preload_ms,
                startup->first_tensor_touch_ms, startup->first_real_forward_ms);
    }
    fprintf(stderr, "qwnrun runtime: backend=%s cuda_compiled=versioned-abi-source "
            "cuda_dll_loaded=%s memory_backend=mmap prefetch_enabled=%s "
            "planned_gpu_bytes=%llu planned_ram_bytes=%llu "
            "planned_nvme_bytes=%llu prefetch_calls=%llu gpu_matmul_count=%llu "
            "cpu_fallback_count=%llu cuda_f32_gemv_count=%llu "
            "cuda_f32_router_gemv_count=%llu gpu_resident_bytes=%llu\n",
            metrics && metrics->backend[0] ? metrics->backend : "CPU",
            decoder->qwn_cuda.available ? "true" : "false",
            decoder->runtime_config.no_prefetch ? "false" : "true",
            (unsigned long long)decoder->residency.gpu_bytes,
            (unsigned long long)decoder->residency.ram_bytes,
            (unsigned long long)decoder->residency.nvme_bytes,
            (unsigned long long)decoder->prefetch_calls,
            (unsigned long long)(metrics ? metrics->cuda_matmul_count : 0),
            (unsigned long long)(metrics ? metrics->cpu_fallback_count : 0),
            (unsigned long long)(metrics ? metrics->cuda_f32_gemv_count : 0),
            (unsigned long long)(metrics ? metrics->cuda_f32_router_gemv_count : 0),
            (unsigned long long)(metrics ? metrics->cuda_resident_bytes : 0));
}

typedef struct { const char *id; } ServeOut;
static void emit_mux(const char *s,int n,void *opaque){
    ServeOut *o=(ServeOut*)opaque;
    printf("DATA %s %d\n",o->id,n);fwrite(s,1,(size_t)n,stdout);putchar('\n');fflush(stdout);
}

#ifdef _WIN32
static HANDLE g_parent_handle = NULL;
static DWORD WINAPI qwn_parent_watchdog(LPVOID unused){
    (void)unused;
    if(g_parent_handle&&WaitForSingleObject(g_parent_handle,INFINITE)==WAIT_OBJECT_0){
        /* The gateway died (crash or force-kill): never outlive it. */
        ExitProcess(0);
    }
    return 0;
}
static void qwn_watch_parent(void){
    const char *pid_text=getenv("QWN_PARENT_PID");
    if(!pid_text||!*pid_text)return;
    DWORD pid=(DWORD)strtoul(pid_text,NULL,10);
    if(pid==0)return;
    g_parent_handle=OpenProcess(SYNCHRONIZE,FALSE,pid);
    if(!g_parent_handle){ExitProcess(0);}   /* parent already gone */
    HANDLE thread=CreateThread(NULL,0,qwn_parent_watchdog,NULL,0,NULL);
    if(thread)CloseHandle(thread);
}
#else
static void qwn_watch_parent(void){}
#endif

static uint64_t qwn_hash_bytes(uint64_t h, const void *data, size_t bytes) {
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < bytes; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

/* State checksums for prefill A/B evidence. KV is hashed over the logical
 * tokens only, so reuse of physical pages between runs cannot hide a
 * difference; the GDN recurrent/conv states are contiguous. */
static uint64_t qwn_prefill_kv_hash(const QwnDecoder *d) {
    uint64_t h = 1469598103934665603ULL;
    if (d->use_paged_kv) {
        const QwnKVBlockPool *pool = &d->paged_kv;
        int HD = pool->head_dim, HK = pool->kv_heads;
        int tokens = d->paged_table.num_tokens;
        size_t block_stride = (size_t)pool->layers * (size_t)HK *
                              QWN_PAGE_BLOCK_SIZE * (size_t)HD;
        for (int l = 0; l < pool->layers; l++) {
            for (int t = 0; t < tokens; t++) {
                int bi = t / QWN_PAGE_BLOCK_SIZE;
                int off = t % QWN_PAGE_BLOCK_SIZE;
                if (!d->paged_table.block_ids || bi >= d->paged_table.block_count) continue;
                int phys = d->paged_table.block_ids[bi];
                size_t base = (size_t)phys * block_stride +
                              (size_t)l * (size_t)HK * QWN_PAGE_BLOCK_SIZE * (size_t)HD;
                for (int kh = 0; kh < HK; kh++) {
                    size_t o = base + (size_t)kh * QWN_PAGE_BLOCK_SIZE * (size_t)HD +
                               (size_t)off * (size_t)HD;
                    h = qwn_hash_bytes(h, pool->key_data + o, (size_t)HD * 2);
                    h = qwn_hash_bytes(h, pool->val_data + o, (size_t)HD * 2);
                }
            }
        }
    }
    return h;
}

static uint64_t qwn_prefill_gdn_hash(const QwnDecoder *d) {
    uint64_t h = 1469598103934665603ULL;
    if (d->ssm_states)
        h = qwn_hash_bytes(h, d->ssm_states,
                           (size_t)d->cfg.layers * d->ssm_state_layer_stride * sizeof(float));
    if (d->ssm_conv_states)
        h = qwn_hash_bytes(h, d->ssm_conv_states,
                           (size_t)d->cfg.layers * d->ssm_conv_layer_stride * sizeof(float));
    return h;
}

static int serve_mode(const char *model, const QwnRuntimeConfig *runtime_config){
    QwnRuntimeConfig config;
    if (runtime_config) config = *runtime_config;
    else qwn_runtime_config_default(&config);
    qwn_watch_parent();    if (getenv("CTX") && atoi(getenv("CTX")) > 0) config.context_size = atoi(getenv("CTX"));
    if (getenv("NGEN") && atoi(getenv("NGEN")) > 0) config.max_tokens = atoi(getenv("NGEN"));
    print_build_info(&config);
    double serve_started = wall_seconds();
    double model_load_started = serve_started;
    QwnDecoder d;const char *error=NULL;
    if(qwn_decoder_open_with_config(&d,model,&config,&error)!=0){fprintf(stderr,"qwnrun: %s\n",error?error:"open");return 1;}
    if (config.speculative_decoding && strcmp(config.thinking_mode, "none") != 0) {
        fprintf(stderr, "qwnrun: --speculative cannot be combined with thinking mode\n");
        qwn_decoder_close(&d);
        return 2;
    }
    double model_loaded = wall_seconds();
    print_runtime_info(&d);
    if(getenv("SERVE")){
        printf("\x01\x01READY\x01\x01\nSTAT 0 0.000 0.0 0.0 0 0 "
               "model_load_ms=%.3f runtime_ready_ms=%.3f file_open_ms=%.3f "
               "mmap_ms=%.3f metadata_parse_ms=%.3f tokenizer_init_ms=%.3f "
               "kv_cache_alloc_ms=%.3f advisory_preload_ms=%.3f "
               "first_tensor_touch_ms=%.3f first_real_forward_ms=Unavailable "
               "pid=%lu backend_requested=%s thinking_mode=%s context_size=%d "
               "max_tokens=%d seed=%d kv_cache_mode=%s quantization=%s kernel_requested=%s\n",
               (model_loaded - model_load_started) * 1000.0,
               (wall_seconds() - serve_started) * 1000.0,
               d.startup_metrics.file_open_ms, d.startup_metrics.mmap_ms,
               d.startup_metrics.metadata_parse_ms, d.startup_metrics.tokenizer_init_ms,
               d.startup_metrics.kv_cache_alloc_ms, d.startup_metrics.advisory_preload_ms,
               d.startup_metrics.first_tensor_touch_ms,
               qwn_process_id(),
               qwn_runtime_backend_name(config.backend), config.thinking_mode,
               config.context_size, config.max_tokens, config.seed,
               config.kv_cache_mode, config.quantization, config.kernel);
        fflush(stdout);
    }
    QwnPrefixAnchor prefix_anchor;
    qwn_prefix_anchor_init(&d, &prefix_anchor);
    char line[512];
    while(fgets(line,sizeof(line),stdin)){
        char id[64];int slot=0,bytes=0,max_tokens=config.max_tokens;float temp=0,top_p=1;int token_fwd=0;
        int prefill_count=0,prefill_base=0,think_threshold=-1;
        char think_level[16]={0};
        if(strncmp(line,"PING",4)==0){
            printf("PONG\n");fflush(stdout);
        }else if(strncmp(line,"PROBE",5)==0){
            QwnHardwareProbe pr;
            if (qwn_run_hardware_probe(config.cpu_threads, &pr) == 0) {
                printf("PROBE begin rates v1\n");
                printf("isa=%s q8_kernel=%s physical_cores=%d optimal_threads=%d "
                       "q4_gb_s=%.2f q8_gb_s=%.2f st_q4_gb_s=%.2f "
                       "est_7b_q4_tps=%.2f est_27b_q4_tps=%.2f probe_ms=%.1f\n",
                       pr.isa_name, pr.q8_kernel_name, pr.physical_cores, pr.optimal_threads,
                       pr.best_q4_0_gb_s, pr.best_q8_0_gb_s, pr.single_thread_q4_0_gb_s,
                       pr.peak_tok_per_sec_est_7b_q4, pr.peak_tok_per_sec_est_27b_q4,
                       pr.probe_duration_ms);
                printf("PROBE end\n");
            } else {
                printf("ERROR probe-failed\n");
            }
            fflush(stdout);
        }else if(strncmp(line,"CONFIG",6)==0){
            printf("CONFIG dim=%d vocab=%d layers=%d head_dim=%d rope_dim=%d ssm_inner=%d ssm_groups=%d\n",d.cfg.hidden,d.cfg.vocab,d.cfg.layers,d.cfg.head_dim,d.cfg.rope_dim,d.cfg.ssm_inner,d.cfg.ssm_groups);fflush(stdout);
        }else if(strncmp(line,"RESET",5)==0){
            qwn_decoder_reset(&d);
            prefix_anchor.cp.is_valid=0;prefix_anchor.token_count=0;prefix_anchor.next_capture_pos=0;
            printf("RESET\n");fflush(stdout);
        }else if(sscanf(line,"BATCH %d",&token_fwd)==1){
            int requested = token_fwd < 0 ? 0 : token_fwd;
            if (requested > d.prefill_capacity) requested = d.prefill_capacity;
            d.prefill_batch = requested;
            printf("BATCH %d capacity=%d\n", d.prefill_batch, d.prefill_capacity);fflush(stdout);
        }else if(sscanf(line,"PREFILL_IDS %d %d",&prefill_count,&prefill_base)==2){
            if(prefill_count<1||prefill_count>4096){
                printf("ERROR invalid-prefill-count\n");fflush(stdout);continue;
            }
            qwn_decoder_reset(&d);
            if(prefill_count>d.cfg.max_ctx){
                printf("ERROR context-limit\n");fflush(stdout);continue;
            }
            int *pids=(int*)malloc((size_t)prefill_count*sizeof(int));
            if(!pids){printf("ERROR out-of-memory\n");fflush(stdout);continue;}
            for(int i=0;i<prefill_count;i++){
                int id_value=(prefill_base+i*37)%d.cfg.vocab;
                if(id_value<0)id_value+=d.cfg.vocab;
                pids[i]=id_value;
            }
            double t0=wall_seconds();
            int prefill_rc=qwn_decoder_prefill(&d,pids,prefill_count);
            double prefill_ms=(wall_seconds()-t0)*1000.0;
            free(pids);
            if(prefill_rc!=0){
                printf("ERROR prefill-failed\n");fflush(stdout);continue;
            }
            printf("PREFILL_DONE tokens=%d prefill_ms=%.3f batch=%d calls=%llu btokens=%llu mode=%s "
                   "moe_calls=%llu moe_tokens=%llu moe_experts=%llu moe_hash=%016llx\n",
                   prefill_count,prefill_ms,d.prefill_batch,
                   (unsigned long long)d.runtime_metrics.prefill_batch_calls,
                   (unsigned long long)d.runtime_metrics.prefill_batch_tokens,
                   d.runtime_metrics.prefill_batch_mode[0]?
                       d.runtime_metrics.prefill_batch_mode:"Unavailable",
                   (unsigned long long)d.runtime_metrics.moe_grouped_calls,
                   (unsigned long long)d.runtime_metrics.moe_grouped_tokens,
                   (unsigned long long)d.runtime_metrics.moe_grouped_experts,
                   (unsigned long long)d.runtime_metrics.moe_topk_hash);
            printf("LOGITS %d\n",d.cfg.vocab);
            for(int i=0;i<d.cfg.vocab;i++)printf("%.9g\n",d.logits[i]);
            printf("STATE kv=%016llx gdn=%016llx pos=%d\n",
                   (unsigned long long)qwn_prefill_kv_hash(&d),
                   (unsigned long long)qwn_prefill_gdn_hash(&d),d.position);
            fflush(stdout);
        }else if(sscanf(line,"TPREFILL %d %d %15s %d",&prefill_count,&prefill_base,
                        think_level,&think_threshold)>=3){
            if(prefill_count<1||prefill_count>4096){
                printf("ERROR invalid-prefill-count\n");fflush(stdout);continue;
            }
            if(strcmp(think_level,"low")!=0&&strcmp(think_level,"medium")!=0&&
               strcmp(think_level,"high")!=0){
                printf("ERROR invalid-thinking-level\n");fflush(stdout);continue;
            }
            qwn_decoder_reset(&d);
            if(prefill_count>d.cfg.max_ctx){
                printf("ERROR context-limit\n");fflush(stdout);continue;
            }
            int *pids=(int*)malloc((size_t)prefill_count*sizeof(int));
            if(!pids){printf("ERROR out-of-memory\n");fflush(stdout);continue;}
            for(int i=0;i<prefill_count;i++){
                int id_value=(prefill_base+i*37)%d.cfg.vocab;
                if(id_value<0)id_value+=d.cfg.vocab;
                pids[i]=id_value;
            }
            QwnThinkingConfig think=qwn_thinking_default_config(
                qwn_thinking_parse_level(think_level));
            if(think_threshold>=0)think.early_exit_threshold=think_threshold;
            float *conf=(float*)calloc((size_t)d.cfg.layers,sizeof(float));
            if(!conf){free(pids);printf("ERROR out-of-memory\n");fflush(stdout);continue;}
            think.confidence_buffer=conf;
            double t0=wall_seconds();
            int prefill_rc=qwn_decoder_prefill_thinking(&d,pids,prefill_count,&think);
            double prefill_ms=(wall_seconds()-t0)*1000.0;
            free(pids);
            if(prefill_rc!=0){
                free(conf);printf("ERROR prefill-failed\n");fflush(stdout);continue;
            }
            printf("PREFILL_DONE tokens=%d prefill_ms=%.3f batch=%d calls=%llu btokens=%llu mode=%s "
                   "moe_calls=%llu moe_tokens=%llu moe_experts=%llu moe_hash=%016llx\n",
                   prefill_count,prefill_ms,d.prefill_batch,
                   (unsigned long long)d.runtime_metrics.prefill_batch_calls,
                   (unsigned long long)d.runtime_metrics.prefill_batch_tokens,
                   d.runtime_metrics.prefill_batch_mode[0]?
                       d.runtime_metrics.prefill_batch_mode:"Unavailable",
                   (unsigned long long)d.runtime_metrics.moe_grouped_calls,
                   (unsigned long long)d.runtime_metrics.moe_grouped_tokens,
                   (unsigned long long)d.runtime_metrics.moe_grouped_experts,
                   (unsigned long long)d.runtime_metrics.moe_topk_hash);
            printf("LOGITS %d\n",d.cfg.vocab);
            for(int i=0;i<d.cfg.vocab;i++)printf("%.9g\n",d.logits[i]);
            printf("THINK level=%s exit=%d confidence=%.9g buffer_hash=%016llx decisions=%llu skipped=%llu\n",
                   qwn_thinking_level_name(think.level),think.last_exit_layer,
                   think.last_confidence,
                   (unsigned long long)qwn_hash_bytes(1469598103934665603ULL,(const void*)conf,
                                                       (size_t)d.cfg.layers*sizeof(float)),
                   (unsigned long long)d.runtime_metrics.early_exit_decisions,
                   (unsigned long long)d.runtime_metrics.layers_skipped);
            printf("STATE kv=%016llx gdn=%016llx pos=%d\n",
                   (unsigned long long)qwn_prefill_kv_hash(&d),
                   (unsigned long long)qwn_prefill_gdn_hash(&d),d.position);
            free(conf);
            fflush(stdout);
        }else if(sscanf(line,"MTP_FORWARD %d",&token_fwd)==1){
            const float *l_out=NULL;
            if (qwn_decoder_mtp_forward(&d,token_fwd,&l_out) != 0) {
                printf("ERROR native_mtp_unavailable_or_failed\n");fflush(stdout);
                continue;
            }
            printf("LOGITS %d\n",d.cfg.vocab);
            for(int i=0;i<d.cfg.vocab;i++)printf("%.9g\n",l_out[i]);
            fflush(stdout);
        }else if(sscanf(line,"FORWARD %d",&token_fwd)==1){
            const float *l_out=NULL;
            qwn_decoder_forward(&d,token_fwd,&l_out);
            printf("LOGITS %d\n",d.cfg.vocab);
            for(int i=0;i<d.cfg.vocab;i++){
                printf("%f\n",l_out[i]);
            }
            fflush(stdout);
        }else if(sscanf(line,"TOKENIZE %d",&bytes)==1){
            if(bytes<0||bytes>(16<<20)){
                printf("ERROR invalid-tokenize-size\n");fflush(stdout);continue;
            }
            char *text=(char*)malloc((size_t)bytes+1);
            if(!text){printf("ERROR out-of-memory\n");fflush(stdout);continue;}
            if(fread(text,1,(size_t)bytes,stdin)!=(size_t)bytes){free(text);break;}
            text[bytes]=0;
            if(fgetc(stdin)!='\n'){free(text);break;}
            int token_cap=d.cfg.max_ctx>0?d.cfg.max_ctx:4096;
            int *token_ids=(int*)malloc((size_t)token_cap*sizeof(int));
            if(!token_ids){free(text);printf("ERROR out-of-memory\n");fflush(stdout);continue;}
            int token_count=tok_encode(&d.tokenizer,text,bytes,token_ids,token_cap);
            free(text);
            if(token_count<0)token_count=0;
            printf("TOKENS %d\n",token_count);
            for(int i=0;i<token_count;i++)printf("%d\n",token_ids[i]);
            free(token_ids);
            fflush(stdout);
        }else if(strncmp(line,"SUBMIT ",7)==0){
            char req_thinking_opt[32]="";
            int scanned=sscanf(line,"SUBMIT %63s %d %d %d %f %f thinking=%31s",
                               id,&slot,&bytes,&max_tokens,&temp,&top_p,req_thinking_opt);
            if(scanned>=6){
            double request_started = wall_seconds();
            (void)slot;
            if(bytes<0||bytes>(16<<20)){printf("ERROR %s invalid-prompt-size\n",id);fflush(stdout);continue;}
            char *prompt=(char*)malloc((size_t)bytes+1);if(!prompt){printf("ERROR %s out-of-memory\n",id);fflush(stdout);continue;}
            if(fread(prompt,1,(size_t)bytes,stdin)!=(size_t)bytes){free(prompt);break;}
            prompt[bytes]=0;if(fgetc(stdin)!='\n'){free(prompt);break;}
            if(!isfinite(temp)||!isfinite(top_p)||temp<0.0f||top_p<0.0f||top_p>1.0f){
                free(prompt);printf("ERROR %s invalid-sampling-options\n",id);fflush(stdout);continue;
            }
            if(req_thinking_opt[0] &&
               strcmp(req_thinking_opt,"none")!=0 &&
               strcmp(req_thinking_opt,"medium")!=0 && strcmp(req_thinking_opt,"high")!=0){
                free(prompt);printf("ERROR %s invalid-thinking-level\n",id);fflush(stdout);continue;
            }
            const char *req_thinking = req_thinking_opt[0] ? req_thinking_opt : config.thinking_mode;
            int effective_ctx = d.cfg.max_ctx;
            int *ids=(int*)malloc((size_t)effective_ctx*sizeof(int));if(!ids){free(prompt);printf("ERROR %s out-of-memory\n",id);fflush(stdout);continue;}
            int count=tok_encode(&d.tokenizer,prompt,bytes,ids,effective_ctx-1);
            if (count <= 0) {
                count = bytes < effective_ctx - 1 ? bytes : effective_ctx - 1;
                for (int i = 0; i < count; i++) ids[i] = (unsigned char)prompt[i];
            }
            free(prompt);
            if (count <= 0) {
                free(ids);
                printf("ERROR %s empty-prompt\n", id); fflush(stdout);
                continue;
            }
            if(d.cfg.bos_id>=0&&count<effective_ctx){memmove(ids+1,ids,(size_t)count*sizeof(int));ids[0]=d.cfg.bos_id;count++;}
            int reused_prefix = 0;
            double reset_started = wall_seconds();
            qwn_decoder_prepare_prefix_resume(&d, ids, count, &prefix_anchor, &reused_prefix);
            double kv_reset_ms = (wall_seconds() - reset_started) * 1000.0;
            ServeOut out={id};
            if (max_tokens <= 0 || max_tokens > config.max_tokens) max_tokens = config.max_tokens;
            int generated;
            QwnSpecCounters speculative_counters;
            memset(&speculative_counters, 0, sizeof(speculative_counters));
            if (config.speculative_decoding) {
                QwnSpecContext speculative;
                int spec_rc = qwn_decoder_has_native_mtp(&d)
                    ? qwn_speculative_mtp_init(&speculative, &d,
                                               config.speculative_draft_length)
                    : qwn_speculative_self_init(&speculative, &d,
                                                config.speculative_draft_length);
                if (spec_rc != QWN_SPEC_OK) {
                    generated = -1;
                } else {
                    d.pending_anchor = &prefix_anchor;
                    generated = qwn_speculative_generate_resumed(&speculative, ids, count, max_tokens,
                                                                 temp, top_p, reused_prefix, emit_mux, &out);
                    d.pending_anchor = NULL;
                    speculative_counters = *qwn_speculative_counters(&speculative);
                    qwn_speculative_free(&speculative);
                }
            } else if (strcmp(req_thinking, "none") == 0) {
                generated=qwn_decoder_generate_resumed(&d,ids,count,reused_prefix,max_tokens,temp,top_p,&prefix_anchor,emit_mux,&out);
            } else {
                QwnThinkingLevel level = qwn_thinking_parse_level(req_thinking);
                QwnThinkingConfig thinking = qwn_thinking_default_config(level);
                generated=qwn_decoder_generate_thinking_resumed(&d,ids,count,reused_prefix,max_tokens,temp,top_p,
                                                                &thinking,&prefix_anchor,emit_mux,&out);
            }
            free(ids);
            if(generated<0){
                fprintf(stderr, "qwnrun result: status=error tokens=0\n");
                printf("ERROR %s generation-failed\n",id);fflush(stdout);continue;
            }
            qwn_decoder_refresh_runtime_metrics(&d);
            const QwnGenerationMetrics *generation = qwn_decoder_generation_metrics(&d);
            double prefill_tps = generation && generation->prefill_ms > 0.0 ?
                (double)generation->prompt_tokens / (generation->prefill_ms / 1000.0) : 0.0;
            double decode_tps = generation && generation->decode_wall_ms > 0.0 ?
                (double)generation->generated_tokens / (generation->decode_wall_ms / 1000.0) : 0.0;
            printf("DONE %s STAT %d %.6f 0 0 %d %d "
                   "prefill_ms=%.3f prefill_tok_per_sec=%.6f "
                   "first_token_ms=%.3f decode_wall_ms=%.3f "
                   "decode_tok_per_sec=%.6f sampling_ms=%.3f prefix_reused_tokens=%d kv_reset_ms=%.3f pid=%lu actual_device=%d backend_actual=%s "
                   "kernel=%s cuda_dll_sha256=%s gpu_matmul_count=%llu cpu_fallback_count=%llu "
                   "cuda_f32_gemv_count=%llu cuda_f32_router_gemv_count=%llu "
                   "gpu_kernel_launch_count=%llu gpu_projection_count=%llu "
                   "gpu_upload_count=%llu gpu_upload_bytes=%llu gpu_resident_bytes=%llu "
                   "unsupported_projection_count=%llu "
                   "gpu_kernel_ms=%.3f gpu_transfer_ms=%.3f gpu_sync_ms=%.3f "
                   "cuda_kernel_type=%s cuda_backend_reason=%s "
                   "active_threads=%d dispatch_reason=%s model_dtype=%s "
                   "final_lm_head_calls=%llu intermediate_lm_head_calls=%llu "
                   "final_lm_head_ms=%.3f intermediate_lm_head_ms=%.3f "
                   "early_exit_decisions=%llu layers_skipped=%llu tokens_saved=%llu "
                   "activation_sum_precompute_calls=%llu activation_sum_reuse_count=%llu "
                   "activation_sum_recompute_count=%llu activation_sum_mode=%s "
                   "hypervsq2_logical_weight_bytes=%llu hypervsq2_logical_flops=%llu "
                   "hypervsq2_kernel_ms=%.3f swiglu_calls=%llu swiglu_elements=%llu swiglu_ms=%.3f "
             "hypervsq2_reductions_per_row=%d hypervsq2_reduction_mode=%s "
             "delayed_reduction_invocation_count=%llu "
              "logical_tensor_visits=%llu logical_repeated_tensor_accesses=%llu "
                   "logical_tensors_skipped=%llu logical_embedding_bytes=%llu "
                   "logical_attention_bytes=%llu logical_ffn_bytes=%llu "
                   "logical_lm_head_bytes=%llu logical_other_weight_bytes=%llu "
                   "logical_kv_bytes=%llu logical_activation_bytes=%llu logical_temporary_bytes=%llu "
                   "thinking_mode=%s decode_function=%s config_backend=%s context_size=%d "
                   "max_tokens=%d seed=%d kv_cache_mode=%s kv_cache_mode_actual=%s "
                   "kv_cache_active=%d kv_cache_algorithm=%s kv_cache_kernel=%s "
                   "kv_cache_allocated_bytes=%llu kv_cache_kernel_count=%llu "
                   "kv_cache_upload_bytes=%llu kv_cache_kernel_ms=%.3f "
                   "kv_cache_transfer_ms=%.3f kv_cache_append_count=%llu "
                   "kv_cache_attention_reads=%llu quantization=%s kernel_requested=%s "
                   "speculative_status=%s speculative_drafted=%llu speculative_accepted=%llu "
                   "speculative_rejected=%llu speculative_target_passes=%llu "
                   "speculative_acceptance_rate=%.6f speculative_effective_tokens_per_target_pass=%.6f "
                   "temperature=%.8g top_p=%.8g first_real_forward_ms=%.3f "
                   "total_end_to_end_ms=%.3f\n",
                   id, generated, decode_tps, count, generated>=max_tokens,
                   generation ? generation->prefill_ms : 0.0, prefill_tps,
                   generation ? generation->first_token_ms : 0.0,
                   generation ? generation->decode_wall_ms : 0.0, decode_tps,
                   generation ? generation->sampling_ms : 0.0, reused_prefix, kv_reset_ms,
                   qwn_process_id(),
                   strcmp(d.runtime_metrics.backend, "cuda") == 0 ?
                       d.runtime_metrics.cuda_device : -1,
                   d.runtime_metrics.backend[0] ? d.runtime_metrics.backend : "Unavailable",
                   d.runtime_metrics.kernel[0] ? d.runtime_metrics.kernel : "Unavailable",
                   d.runtime_metrics.cuda_dll_hash[0] ? d.runtime_metrics.cuda_dll_hash : "Unavailable",
                   (unsigned long long)d.runtime_metrics.cuda_matmul_count,
                   (unsigned long long)d.runtime_metrics.cpu_fallback_count,
                   (unsigned long long)d.runtime_metrics.cuda_f32_gemv_count,
                   (unsigned long long)d.runtime_metrics.cuda_f32_router_gemv_count,
                   (unsigned long long)d.runtime_metrics.gpu_kernel_launch_count,
                   (unsigned long long)d.runtime_metrics.gpu_projection_count,
                   (unsigned long long)d.runtime_metrics.gpu_upload_count,
                   (unsigned long long)d.runtime_metrics.cuda_upload_bytes,
                   (unsigned long long)d.runtime_metrics.cuda_resident_bytes,
                   (unsigned long long)d.runtime_metrics.unsupported_projection_count,
                   d.runtime_metrics.gpu_kernel_ms,
                   d.runtime_metrics.gpu_transfer_ms,
                   d.runtime_metrics.gpu_sync_ms,
                   d.runtime_metrics.cuda_kernel_type[0] ? d.runtime_metrics.cuda_kernel_type : "Unavailable",
                   d.runtime_metrics.cuda_backend_reason[0] ? d.runtime_metrics.cuda_backend_reason : "Unavailable",
                   d.runtime_metrics.active_cpu_threads,
                   d.runtime_metrics.dispatch_reason[0] ? d.runtime_metrics.dispatch_reason : "Unavailable",
                   d.embed_weight ? qwn_dtype_name(d.embed_weight->dtype) : "Unavailable",
                   (unsigned long long)d.runtime_metrics.final_lm_head_calls,
                   (unsigned long long)d.runtime_metrics.intermediate_lm_head_calls,
                   d.runtime_metrics.final_lm_head_ms,
                   d.runtime_metrics.intermediate_lm_head_ms,
                   (unsigned long long)d.runtime_metrics.early_exit_decisions,
                   (unsigned long long)d.runtime_metrics.layers_skipped,
                   (unsigned long long)d.runtime_metrics.tokens_saved,
                   (unsigned long long)d.scratch.activation_sum_precompute_calls,
                   (unsigned long long)d.scratch.activation_sum_reuse_count,
                   (unsigned long long)d.scratch.activation_sum_recompute_count,
                   d.scratch.activation_sum_enabled ? "precomputed" : "recomputed",
                   (unsigned long long)d.runtime_metrics.hypervsq2_logical_weight_bytes,
                   (unsigned long long)d.runtime_metrics.hypervsq2_logical_flops,
                   d.runtime_metrics.hypervsq2_kernel_ms,
                   (unsigned long long)d.runtime_metrics.swiglu_calls,
                   (unsigned long long)d.runtime_metrics.swiglu_elements,
                   d.runtime_metrics.swiglu_ms,
                   d.runtime_metrics.hypervsq2_reductions_per_row,
                   d.runtime_metrics.hypervsq2_reduction_mode,
                   (unsigned long long)d.runtime_metrics.hypervsq2_delayed_reduction_invocation_count,
                   (unsigned long long)d.runtime_metrics.logical_tensor_visits,
                   (unsigned long long)d.runtime_metrics.logical_repeated_tensor_accesses,
                   (unsigned long long)d.runtime_metrics.logical_tensors_skipped,
                   (unsigned long long)d.runtime_metrics.logical_embedding_bytes,
                   (unsigned long long)d.runtime_metrics.logical_attention_bytes,
                   (unsigned long long)d.runtime_metrics.logical_ffn_bytes,
                   (unsigned long long)d.runtime_metrics.logical_lm_head_bytes,
                   (unsigned long long)d.runtime_metrics.logical_other_weight_bytes,
                   (unsigned long long)d.runtime_metrics.logical_kv_bytes,
                   (unsigned long long)d.runtime_metrics.logical_activation_bytes,
                   (unsigned long long)d.runtime_metrics.logical_temporary_bytes,
                   req_thinking,
                   strcmp(req_thinking, "none") == 0 ? "qwn_decoder_generate" : "qwn_decoder_generate_thinking",
                   qwn_runtime_backend_name(config.backend), config.context_size, config.max_tokens,
                   config.seed, config.kv_cache_mode,
                   d.runtime_metrics.kv_cache_mode_actual,
                   d.runtime_metrics.kv_cache_active,
                   d.runtime_metrics.kv_cache_algorithm,
                   d.runtime_metrics.kv_cache_kernel,
                   (unsigned long long)d.runtime_metrics.kv_cache_allocated_bytes,
                   (unsigned long long)d.runtime_metrics.kv_cache_kernel_count,
                   (unsigned long long)d.runtime_metrics.kv_cache_upload_bytes,
                   d.runtime_metrics.kv_cache_kernel_ms,
                   d.runtime_metrics.kv_cache_transfer_ms,
                   (unsigned long long)d.runtime_metrics.kv_cache_append_count,
                   (unsigned long long)d.runtime_metrics.kv_cache_attention_reads,
                   config.quantization, config.kernel,
                   config.speculative_decoding ? speculative_counters.status : "DISABLED",
                   (unsigned long long)speculative_counters.proposed_tokens,
                   (unsigned long long)speculative_counters.accepted_tokens,
                   (unsigned long long)speculative_counters.rejected_tokens,
                   (unsigned long long)speculative_counters.target_passes,
                   speculative_counters.acceptance_rate,
                   speculative_counters.effective_tokens_per_target_pass,
                   temp, top_p,
                   d.startup_metrics.first_real_forward_ms,
                   (wall_seconds() - request_started) * 1000.0);
            fflush(stdout);
            print_runtime_info(&d);
            } else {
                printf("ERROR unknown malformed-submit\n");
                fflush(stdout);
            }
        }else if(sscanf(line,"CANCEL %63s",id)==1){
            printf("ERROR %s CANCELLED\n",id);fflush(stdout);
        }
    }
    qwn_prefix_anchor_free(&prefix_anchor);
    qwn_decoder_close(&d);return 0;
}

#ifdef _WIN32
/* The MSVC CRT exposes argv through the active ANSI code page.  Arabic and
 * other non-ASCII prompts would reach the UTF-8 tokenizer as mojibake. */
static char **qwn_utf8_argv(int *out_argc){
    typedef LPWSTR *(WINAPI *cmdline_to_argv_fn)(LPCWSTR,int*);
    HMODULE shell=LoadLibraryW(L"shell32.dll");
    if(!shell) return NULL;
    cmdline_to_argv_fn convert=(cmdline_to_argv_fn)(void*)GetProcAddress(shell,"CommandLineToArgvW");
    if(!convert){ FreeLibrary(shell); return NULL; }
    int wargc=0;
    LPWSTR *wargv=convert(GetCommandLineW(),&wargc);
    if(!wargv){ FreeLibrary(shell); return NULL; }
    char **args=(char**)calloc((size_t)wargc+1,sizeof(char*));
    if(!args){ LocalFree(wargv); FreeLibrary(shell); return NULL; }
    for(int i=0;i<wargc;i++){
        int n=WideCharToMultiByte(CP_UTF8,0,wargv[i],-1,NULL,0,NULL,NULL);
        if(n<=0){ n=1; }
        args[i]=(char*)malloc((size_t)n);
        if(!args[i] || WideCharToMultiByte(CP_UTF8,0,wargv[i],-1,args[i],n,NULL,NULL)<=0){
            for(int j=0;j<i;j++) free(args[j]);
            free(args); LocalFree(wargv); FreeLibrary(shell); return NULL;
        }
    }
    LocalFree(wargv); FreeLibrary(shell);
    *out_argc=wargc;
    return args;
}
#endif

static void print_usage(void) {
    fprintf(stderr,
        "Qwanto Native Inference Engine (qwnrun)\n"
        "usage:\n"
        "  qwnrun model.qwn 'prompt' [max_tokens] [ctx] [options]\n"
        "  qwnrun model.qwn --serve [options]\n"
        "  qwnrun --build-info [--json] | --probe [--json] | --list-gpus | --version\n\n"
        "options:\n"
        "  --backend auto|cpu|cuda    Compute backend (default: auto)\n"
        "  --gpu                      Shorthand for --backend cuda\n"
        "  --gpu-device N             CUDA device index\n"
        "  --threads N                CPU worker threads (default: physical cores)\n"
        "  --ctx-size N               Context window tokens (default: 4096)\n"
        "  --max-tokens N             Max tokens to generate (default: 256)\n"
        "  --temp F / --top-p F       Sampling temperature and nucleus top-p\n"
        "  --seed N                   RNG seed\n"
        "  --thinking none|medium|high       Thinking / early-exit mode (default: medium)\n"
        "  --expected-sha256 HEX64    Expected SHA-256 digest for model verification\n"
        "  --register-model           Register a verified model in verified-models.json (requires expected SHA-256 or manifest)\n"
        "  --kv-cache fp16|q8|turboquant-q4|turboquant-paper|auto\n"
        "  --kernel auto|scalar|avx2|vnni\n"
        "  --prefill-batch N          Batched prefill chunk size (0..128, default: 64)\n"
        "  --speculative              Use batched MTP or lossless self-speculative N-gram decoding\n"
        "  --no-resume                Disable cross-request KV/SSM prefix resume\n"
        "  --no-prefetch              Disable async and advisory page prefetching\n"
        "  --probe                    Measure live DRAM GEMV rates and optimal thread count\n"
        "  --ppl                      Evaluate perplexity on the prompt\n");
}

static void print_probe_info(const QwnRuntimeConfig *config, int json) {
    QwnHardwareProbe pr;
    int req_threads = config && config->cpu_threads > 0 ? config->cpu_threads : 0;
    if (qwn_run_hardware_probe(req_threads, &pr) != 0) {
        if (json) printf("{\"status\":\"error\"}\n");
        else fprintf(stderr, "qwnrun: hardware probe failed\n");
        return;
    }
    if (json) {
        printf("{\"status\":\"ok\",\"isa\":\"%s\",\"q8_kernel\":\"%s\","
               "\"physical_cores\":%d,\"optimal_threads\":%d,"
               "\"q4_0_gb_s\":%.2f,\"q8_0_gb_s\":%.2f,\"single_thread_q4_0_gb_s\":%.2f,"
               "\"est_7b_q4_tok_s\":%.2f,\"est_27b_q4_tok_s\":%.2f,"
               "\"probe_ms\":%.1f,\"sweeps\":[",
               pr.isa_name, pr.q8_kernel_name, pr.physical_cores, pr.optimal_threads,
               pr.best_q4_0_gb_s, pr.best_q8_0_gb_s, pr.single_thread_q4_0_gb_s,
               pr.peak_tok_per_sec_est_7b_q4, pr.peak_tok_per_sec_est_27b_q4,
               pr.probe_duration_ms);
        for (int i = 0; i < pr.tested_count; i++) {
            printf("%s{\"threads\":%d,\"q4_gb_s\":%.2f,\"q8_gb_s\":%.2f}",
                   i ? "," : "", pr.tested_threads[i],
                   pr.q4_gb_s_by_thread[i], pr.q8_gb_s_by_thread[i]);
        }
        printf("]}\n");
    } else {
        printf("qwnrun probe (Basalt-style hardware rates, %.1f ms)\n"
               "  ISA / Kernels    : %s (Q8=%s)\n"
               "  Cores / Optimal  : %d physical -> optimal_threads=%d\n"
               "  Peak DRAM Q4_0   : %.2f GB/s (1T=%.2f GB/s)\n"
               "  Peak DRAM Q8_0   : %.2f GB/s\n"
               "  Dense Ceiling    : ~%.1f tok/s (7B Q4_0) | ~%.1f tok/s (27B Q4_0)\n",
               pr.probe_duration_ms, pr.isa_name, pr.q8_kernel_name,
               pr.physical_cores, pr.optimal_threads,
               pr.best_q4_0_gb_s, pr.single_thread_q4_0_gb_s, pr.best_q8_0_gb_s,
               pr.peak_tok_per_sec_est_7b_q4, pr.peak_tok_per_sec_est_27b_q4);
        printf("  Thread sweep     :");
        for (int i = 0; i < pr.tested_count; i++) {
            printf(" [%dT: Q4=%.1f / Q8=%.1f GB/s]",
                   pr.tested_threads[i], pr.q4_gb_s_by_thread[i], pr.q8_gb_s_by_thread[i]);
        }
        printf("\n");
    }
    fflush(stdout);
}

static int run_register_command(const char *model_path, int argc, char **argv, int start_idx) {
    QwnRuntimeConfig reg_cfg;
    char reg_err[256];
    if (qwn_runtime_config_parse(&reg_cfg, argc, argv, start_idx, reg_err, sizeof(reg_err)) != 0) {
        fprintf(stderr, "qwnrun: %s\n", reg_err);
        return 2;
    }
    const char *reg_error = NULL;
    if (qwn_register_verified_model(model_path, reg_cfg.expected_sha256, &reg_error) != 0) {
        fprintf(stderr, "qwnrun register error: %s\n", reg_error ? reg_error : "registration failed");
        return 1;
    }
    char hex[65] = {0};
    if (qwn_sha256_file_hex(model_path, hex) != 0) snprintf(hex, sizeof(hex), "verified");
    printf("REGISTERED %s sha256=%s\n", model_path, hex);
    return 0;
}

int main(int argc,char **argv){
    /* Keep OpenMP threads warm between per-layer barriers during inference
     * while releasing CPU automatically after 50 ms of idle wait. */
    if (!getenv("OMP_WAIT_POLICY")) {
#ifdef _WIN32
        _putenv("OMP_WAIT_POLICY=ACTIVE");
#else
        setenv("OMP_WAIT_POLICY", "ACTIVE", 0);
#endif
    }
    if (!getenv("KMP_BLOCKTIME")) {
#ifdef _WIN32
        _putenv("KMP_BLOCKTIME=50");
#else
        setenv("KMP_BLOCKTIME", "50", 0);
#endif
    }
    if (!getenv("OMP_PLACES")) {
#ifdef _WIN32
        _putenv("OMP_PLACES=cores");
#else
        setenv("OMP_PLACES", "cores", 0);
#endif
    }
    if (!getenv("OMP_PROC_BIND")) {
#ifdef _WIN32
        _putenv("OMP_PROC_BIND=SPREAD");
#else
        setenv("OMP_PROC_BIND", "SPREAD", 0);
#endif
    }
#ifdef _WIN32
    int utf8_argc=0;
    char **utf8_argv=qwn_utf8_argv(&utf8_argc);
    if(utf8_argv){ argc=utf8_argc; argv=utf8_argv; }
    SetConsoleOutputCP(CP_UTF8);
#endif
    double process_started = wall_seconds();
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    g_executable_path = argc > 0 ? argv[0] : NULL;
    if (argc >= 2 && (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0)) {
        print_usage();
        return 0;
    }
    if (argc >= 2 && (strcmp(argv[1], "--version") == 0 || strcmp(argv[1], "-v") == 0)) {
        printf("qwnrun (Qwanto Native Engine)\n");
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--probe") == 0) {
        QwnRuntimeConfig config;
        char config_error[256];
        if (qwn_runtime_config_parse(&config, argc, argv, 2,
                                     config_error, sizeof(config_error)) != 0) {
            fprintf(stderr, "qwnrun: %s\n", config_error);
            return 2;
        }
        int json = 0;
        for (int i = 2; i < argc; i++) if (strcmp(argv[i], "--json") == 0) json = 1;
        print_probe_info(&config, json);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--build-info") == 0) {
        QwnRuntimeConfig config;
        char config_error[256];
        if (qwn_runtime_config_parse(&config, argc, argv, 2,
                                     config_error, sizeof(config_error)) != 0) {
            fprintf(stderr, "qwnrun: %s\n", config_error);
            return 2;
        }
        int json = 0;
        for (int i = 2; i < argc; i++) if (strcmp(argv[i], "--json") == 0) json = 1;
        if (json) print_build_info_json(&config);
        else print_build_info(&config);
        return 0;
    }
    if (argc >= 2 && (strcmp(argv[1], "--list-gpus") == 0 || strcmp(argv[1], "-l") == 0)) {
        qwn_gpu_list_all_devices();
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--register-model") == 0) {
        if (argc < 3 || argv[2][0] == '-') {
            fprintf(stderr, "qwnrun: --register-model requires <model.qwn> [--expected-sha256 HEX64]\n");
            return 2;
        }
        return run_register_command(argv[2], argc, argv, 3);
    }
    if (argc >= 3 && strcmp(argv[2], "--register-model") == 0) {
        return run_register_command(argv[1], argc, argv, 3);
    }
    if (argc >= 3 && strcmp(argv[2], "--serve") == 0) {
        QwnRuntimeConfig config; char config_error[256];
        if (qwn_runtime_config_parse(&config, argc, argv, 3, config_error, sizeof(config_error)) != 0) {
            fprintf(stderr, "qwnrun: %s\n", config_error); return 2;
        }
        return serve_mode(argv[1], &config);
    }
    if (argc >= 2 && strcmp(argv[1], "--serve") == 0) {
        const char *model = getenv("SNAP");
        if (!model || !*model) {
            if (argc >= 3 && argv[2][0] != '-') model = argv[2];
            else { fprintf(stderr, "SNAP missing\n"); return 2; }
        }
        QwnRuntimeConfig config; char config_error[256];
        int start_idx = (argc >= 3 && argv[2][0] != '-') ? 3 : 2;
        if (qwn_runtime_config_parse(&config, argc, argv, start_idx, config_error, sizeof(config_error)) != 0) {
            fprintf(stderr, "qwnrun: %s\n", config_error); return 2;
        }
        return serve_mode(model, &config);
    }

    if(getenv("SERVE")){
        const char *model=getenv("SNAP");
        int config_start = 1;
        if(!model||!*model){
            if (argc >= 2 && argv[1][0] != '-') {
                model = argv[1];
                config_start = 2;
            } else {
                fprintf(stderr,"SNAP missing\n");
                return 2;
            }
        }
        QwnRuntimeConfig config; char config_error[256];
        if (qwn_runtime_config_parse(&config, argc, argv, config_start, config_error, sizeof(config_error)) != 0) {
            fprintf(stderr, "qwnrun: %s\n", config_error); return 2;
        }
        return serve_mode(model, &config);
    }
    if(argc<3){
        print_usage();
        return 2;
    }

    const char *model_path = argv[1];
    const char *prompt_str = argv[2];
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--help") == 0 || strcmp(argv[a], "-h") == 0) {
            print_usage();
            return 0;
        }
    }
    QwnRuntimeConfig runtime_config;
    char config_error[256];
    if (qwn_runtime_config_parse(&runtime_config, argc, argv, 3,
                                 config_error, sizeof(config_error)) != 0) {
        fprintf(stderr, "qwnrun: %s\n", config_error);
        return 2;
    }
    bool has_max_flag = false;
    bool has_ctx_flag = false;
    int first_opt = argc;
    for (int a = 3; a < argc; a++) {
        if (first_opt == argc && argv[a][0] == '-') first_opt = a;
        if (strcmp(argv[a], "--max-tokens") == 0) has_max_flag = true;
        if (strcmp(argv[a], "--ctx-size") == 0) has_ctx_flag = true;
        if (strcmp(argv[a], "--list-gpus") == 0) {
            qwn_gpu_list_all_devices();
            return 0;
        }
    }
    if (!has_max_flag && first_opt > 3) {
        char *end = NULL;
        long v = strtol(argv[3], &end, 10);
        if (end == argv[3] || *end || v <= 0 || v > 2147483647L) {
            fprintf(stderr, "qwnrun: invalid max_tokens '%s'\n", argv[3]);
            return 2;
        }
        runtime_config.max_tokens = (int)v;
    }
    if (!has_ctx_flag && first_opt > 4) {
        char *end = NULL;
        long v = strtol(argv[4], &end, 10);
        if (end == argv[4] || *end || v <= 0 || v > 2147483647L) {
            fprintf(stderr, "qwnrun: invalid ctx_size '%s'\n", argv[4]);
            return 2;
        }
        runtime_config.context_size = (int)v;
    }
    if (qwn_runtime_config_validate(&runtime_config, config_error, sizeof(config_error)) != 0) {
        fprintf(stderr, "qwnrun: %s\n", config_error);
        return 2;
    }
    const char *think_text = getenv("QWN_THINKING_LEVEL");
    if (!think_text || !*think_text) think_text = getenv("THINKING");
    if (think_text && *think_text) {
        snprintf(runtime_config.thinking_mode, sizeof(runtime_config.thinking_mode), "%s", think_text);
        if (qwn_runtime_config_validate(&runtime_config, config_error, sizeof(config_error)) != 0) {
            fprintf(stderr, "qwnrun: %s\n", config_error);
            return 2;
        }
    }
    print_build_info(&runtime_config);
    int max_tokens = runtime_config.max_tokens;

    QwnDecoder decoder;const char *error=NULL;
    if(qwn_decoder_open_with_config(&decoder,model_path,&runtime_config,&error)!=0){
        fprintf(stderr,"qwnrun open error: %s\n",error?error:"open failed");return 1;
    }
    if (runtime_config.speculative_decoding && strcmp(runtime_config.thinking_mode, "none") != 0) {
        fprintf(stderr, "qwnrun: --speculative cannot be combined with thinking mode\n");
        qwn_decoder_close(&decoder); return 2;
    }
    print_runtime_info(&decoder);
    char *file_prompt_buf = NULL;
    FILE *pf = fopen(prompt_str, "rb");
    if (pf) {
        fseek(pf, 0, SEEK_END);
        long fsz = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        if (fsz > 0 && fsz < (16 << 20)) {
            file_prompt_buf = (char *)malloc((size_t)fsz + 1);
            if (file_prompt_buf) {
                size_t rd = fread(file_prompt_buf, 1, (size_t)fsz, pf);
                file_prompt_buf[rd] = '\0';
                prompt_str = file_prompt_buf;
            }
        }
        fclose(pf);
    }
    int max_prompt=decoder.cfg.max_ctx>8?decoder.cfg.max_ctx-8:decoder.cfg.max_ctx;
    int *ids=(int*)malloc((size_t)max_prompt*sizeof(int));if(!ids){
        if (file_prompt_buf) free(file_prompt_buf);
        fprintf(stderr,"qwnrun: malloc failed\n");return 1;
    }
    int count=tok_encode(&decoder.tokenizer,prompt_str,(int)strlen(prompt_str),ids,max_prompt);
    if(count<=0){
        fprintf(stderr,"qwnrun: prompt encoded to zero tokens (vocab size %d)\n", decoder.tokenizer.n_ids);
        /* Fallback: use raw byte tokens */
        count = (int)strlen(prompt_str);
        if(count > max_prompt) count = max_prompt;
        for(int i=0; i<count; i++) ids[i] = (unsigned char)prompt_str[i];
    }
    if(decoder.cfg.bos_id>=0&&count<max_prompt){memmove(ids+1,ids,(size_t)count*sizeof(int));ids[0]=decoder.cfg.bos_id;count++;}
    int valid_count = 0;
    for(int i=0; i<count; i++) {
        if(ids[i] >= 0 && ids[i] < decoder.cfg.vocab) {
            ids[valid_count++] = ids[i];
        }
    }
    if(valid_count == 0) { ids[0] = 1; valid_count = 1; }

    if (runtime_config.eval_perplexity) {
        printf("Evaluating exact Perplexity (PPL) across %d tokens...\n", valid_count);
        fflush(stdout);
        double total_nll = 0.0;
        int evaluated_tokens = 0;
        double t_ppl_start = wall_seconds();
        for (int i = 0; i < valid_count - 1; i++) {
            const float *logits = NULL;
            if (qwn_decoder_forward(&decoder, ids[i], &logits) != 0 || !logits) {
                fprintf(stderr, "qwnrun: forward pass failed at token %d\n", i);
                break;
            }
            int target = ids[i + 1];
            if (target < 0 || target >= decoder.cfg.vocab) continue;

            float max_logit = -1e30f;
            for (int v = 0; v < decoder.cfg.vocab; v++) {
                if (logits[v] > max_logit) max_logit = logits[v];
            }
            double sum_exp = 0.0;
            for (int v = 0; v < decoder.cfg.vocab; v++) {
                sum_exp += exp((double)(logits[v] - max_logit));
            }
            double log_sum_exp = (double)max_logit + log(sum_exp);
            double log_p = (double)logits[target] - log_sum_exp;
            total_nll += -log_p;
            evaluated_tokens++;
        }
        double avg_nll = evaluated_tokens > 0 ? (total_nll / evaluated_tokens) : 0.0;
        double ppl = exp(avg_nll);
        double elapsed = wall_seconds() - t_ppl_start;
        double tps = elapsed > 0.0 ? (double)evaluated_tokens / elapsed : 0.0;
        printf("PPL result: tokens=%d avg_nll=%.4f ppl=%.4f wall_seconds=%.3f tok_per_sec=%.2f\n",
               evaluated_tokens, avg_nll, ppl, elapsed, tps);
        fprintf(stderr, "qwnrun result: status=ok tokens=%d wall_seconds=%.6f ttft_ms=0.000 tok_per_sec=%.6f ppl=%.4f avg_nll=%.4f\n",
                evaluated_tokens, elapsed, tps, ppl, avg_nll);
        if (file_prompt_buf) free(file_prompt_buf);
        free(ids);
        qwn_decoder_close(&decoder);
        return 0;
    }

    if (qwn_stderr_tty()) {
        fprintf(stderr, "\x1b[36m[qwanto]\x1b[0m arch=%s kernel=%s threads=%d kv=%s ctx=%d spec=%s\n",
                decoder.cfg.is_qwen35 ? "qwen35-hybrid" : (decoder.layer_cache && decoder.layer_cache[0].is_moe ? "moe" : "dense"),
                qwn_cpu_kernel_name(), runtime_config.cpu_threads,
                runtime_config.kv_cache_mode, decoder.cfg.max_ctx,
                runtime_config.speculative_decoding ? "on" : "off");
    }
    printf("Prompt tokens: %d, generating up to %d tokens...\n", valid_count, max_tokens); fflush(stdout);
    TimedOutput timing = {wall_seconds(), 0.0, 0};
    const char *temp_text = getenv("QWANTO_TEMP");
    const char *top_text = getenv("QWANTO_TOP_P");
    if (!top_text || !*top_text) top_text = getenv("TOPP");
    QwnThinkingLevel think_lvl = qwn_thinking_parse_level(runtime_config.thinking_mode);
    QwnThinkingConfig think_cfg = qwn_thinking_default_config(think_lvl);

    float temperature = runtime_config.temperature_set
        ? runtime_config.temperature
        : (temp_text && *temp_text ? strtof(temp_text, NULL) : 0.0f);
    float top_p = runtime_config.top_p_set
        ? runtime_config.top_p
        : (top_text && *top_text ? strtof(top_text, NULL) : 1.0f);
    if (!isfinite(temperature) || temperature < 0.0f || !isfinite(top_p) ||
        top_p < 0.0f || top_p > 1.0f) {
        fprintf(stderr, "qwnrun: invalid sampling environment\n");
        free(ids); qwn_decoder_close(&decoder); return 1;
    }
    int rc;
    QwnSpecCounters speculative_counters;
    memset(&speculative_counters, 0, sizeof(speculative_counters));
    if (runtime_config.speculative_decoding) {
        QwnSpecContext speculative;
        int spec_rc = qwn_decoder_has_native_mtp(&decoder)
            ? qwn_speculative_mtp_init(&speculative, &decoder,
                                       runtime_config.speculative_draft_length)
            : qwn_speculative_self_init(&speculative, &decoder,
                                        runtime_config.speculative_draft_length);
        if (spec_rc != QWN_SPEC_OK) {
            rc = -1;
        } else {
            rc = qwn_speculative_generate(&speculative, ids, valid_count, max_tokens,
                                          temperature, top_p, emit_timed, &timing);
            speculative_counters = *qwn_speculative_counters(&speculative);
            qwn_speculative_free(&speculative);
        }
    } else if (strcmp(runtime_config.thinking_mode, "none") == 0) {
        rc=qwn_decoder_generate(&decoder,ids,valid_count,max_tokens,temperature,top_p,emit_timed,&timing);
    } else {
        rc=qwn_decoder_generate_thinking(&decoder,ids,valid_count,max_tokens,temperature,top_p,
                                         &think_cfg,emit_timed,&timing);
    }
    double elapsed = wall_seconds() - timing.started;
    double total_end_to_end_ms = (wall_seconds() - process_started) * 1000.0;
    putchar('\n');

    if(rc < 0) fprintf(stderr,"qwnrun result: status=error tokens=0\nqwnrun: generate failed (rc=%d)\n", rc);
    else {
        const QwnGenerationMetrics *generation = qwn_decoder_generation_metrics(&decoder);
        double ttft = generation && generation->first_token_ms > 0.0 ?
                      generation->first_token_ms : (timing.first_token > 0.0 ?
                      (timing.first_token - timing.started) * 1000.0 : 0.0);
        double tps = elapsed > 0.0 ? (double)rc / elapsed : 0.0;
        const QwnRuntimeMetrics *metrics = qwn_decoder_metrics(&decoder);
        if (qwn_stderr_tty()) {
            fprintf(stderr, "\x1b[32m[qwanto]\x1b[0m %d tok @ \x1b[1;36m%.2f tok/s\x1b[0m · ttft %.1f ms · backend=%s · spec=%s\n",
                    rc, tps, ttft,
                    metrics ? metrics->backend : "cpu",
                    runtime_config.speculative_decoding ? speculative_counters.status : "off");
        }
        fprintf(stderr,"qwnrun result: status=ok tokens=%d wall_seconds=%.6f "
                "ttft_ms=%.3f tok_per_sec=%.6f thinking_level=%s "
                "speculative_status=%s speculative_drafted=%llu speculative_accepted=%llu "
                "speculative_rejected=%llu speculative_target_passes=%llu\n", rc, elapsed, ttft,
                tps, runtime_config.thinking_mode,
                runtime_config.speculative_decoding ? speculative_counters.status : "DISABLED",
                (unsigned long long)speculative_counters.proposed_tokens,
                (unsigned long long)speculative_counters.accepted_tokens,
                (unsigned long long)speculative_counters.rejected_tokens,
                (unsigned long long)speculative_counters.target_passes);

        const QwnStartupMetrics *startup = qwn_decoder_startup_metrics(&decoder);
        fprintf(stderr, "qwnrun result detail: backend=%s kernel=%s gpu_matmul_count=%llu "
                "cpu_fallback_count=%llu cuda_f32_gemv_count=%llu "
                "cuda_f32_router_gemv_count=%llu active_threads=%d dispatch_reason=%s "
                "decode_function=%s thinking_mode=%s prompt_tokens=%d "
                "prefill_ms=%.3f decode_wall_ms=%.3f sampling_ms=%.3f "
                "prefill_tok_per_sec=%.6f decode_tok_per_sec=%.6f generation_wall_ms=%.3f "
                "process_create_ms=Unavailable file_open_ms=%.3f mmap_ms=%.3f "
                "metadata_parse_ms=%.3f tokenizer_init_ms=%.3f kv_cache_alloc_ms=%.3f "
                "advisory_preload_ms=%.3f first_tensor_touch_ms=%.3f "
                "first_real_forward_ms=%.3f total_end_to_end_ms=%.3f "
                "final_lm_head_calls=%llu intermediate_lm_head_calls=%llu "
                "final_lm_head_ms=%.3f intermediate_lm_head_ms=%.3f "
                "early_exit_decisions=%llu layers_skipped=%llu tokens_saved=%llu "
                "activation_sum_precompute_calls=%llu activation_sum_reuse_count=%llu "
                "activation_sum_recompute_count=%llu activation_sum_mode=%s "
                "hypervsq2_logical_weight_bytes=%llu hypervsq2_logical_flops=%llu "
                "hypervsq2_kernel_ms=%.3f swiglu_calls=%llu swiglu_elements=%llu swiglu_ms=%.3f "
                "hypervsq2_reductions_per_row=%d hypervsq2_reduction_mode=%s "
                "delayed_reduction_invocation_count=%llu "
                "logical_tensor_visits=%llu logical_repeated_tensor_accesses=%llu "
                "logical_tensors_skipped=%llu logical_embedding_bytes=%llu "
                "logical_attention_bytes=%llu logical_ffn_bytes=%llu "
                "logical_lm_head_bytes=%llu logical_other_weight_bytes=%llu "
                "logical_kv_bytes=%llu logical_activation_bytes=%llu logical_temporary_bytes=%llu "
                "config_backend=%s context_size=%d max_tokens=%d seed=%d "
                "kv_cache_mode=%s kv_cache_mode_actual=%s kv_cache_active=%d "
                "kv_cache_algorithm=%s kv_cache_kernel=%s kv_cache_allocated_bytes=%llu "
                "kv_cache_kernel_count=%llu kv_cache_upload_bytes=%llu "
                "kv_cache_kernel_ms=%.3f kv_cache_transfer_ms=%.3f "
                "quantization=%s kernel_requested=%s temperature=%.8g top_p=%.8g\n",
                metrics ? metrics->backend : "unknown",
                metrics ? metrics->kernel : "unknown",
                (unsigned long long)(metrics ? metrics->cuda_matmul_count : 0),
                (unsigned long long)(metrics ? metrics->cpu_fallback_count : 0),
                (unsigned long long)(metrics ? metrics->cuda_f32_gemv_count : 0),
                (unsigned long long)(metrics ? metrics->cuda_f32_router_gemv_count : 0),
                metrics ? metrics->active_cpu_threads : 0,
                metrics && metrics->dispatch_reason[0] ? metrics->dispatch_reason : "Unavailable",
                strcmp(runtime_config.thinking_mode, "none") == 0 ? "qwn_decoder_generate" : "qwn_decoder_generate_thinking",
                runtime_config.thinking_mode, generation ? generation->prompt_tokens : 0,
                generation ? generation->prefill_ms : 0.0, generation ? generation->decode_wall_ms : 0.0,
                generation ? generation->sampling_ms : 0.0,
                generation && generation->prefill_ms > 0.0 ?
                    (double)generation->prompt_tokens / (generation->prefill_ms / 1000.0) : 0.0,
                generation && generation->decode_wall_ms > 0.0 ?
                    (double)generation->generated_tokens / (generation->decode_wall_ms / 1000.0) : 0.0,
                elapsed * 1000.0,
                startup ? startup->file_open_ms : 0.0, startup ? startup->mmap_ms : 0.0,
                startup ? startup->metadata_parse_ms : 0.0, startup ? startup->tokenizer_init_ms : 0.0,
                startup ? startup->kv_cache_alloc_ms : 0.0, startup ? startup->advisory_preload_ms : 0.0,
                startup ? startup->first_tensor_touch_ms : 0.0,
                startup ? startup->first_real_forward_ms : 0.0, total_end_to_end_ms,
                (unsigned long long)(metrics ? metrics->final_lm_head_calls : 0),
                (unsigned long long)(metrics ? metrics->intermediate_lm_head_calls : 0),
                metrics ? metrics->final_lm_head_ms : 0.0,
                metrics ? metrics->intermediate_lm_head_ms : 0.0,
                (unsigned long long)(metrics ? metrics->early_exit_decisions : 0),
                (unsigned long long)(metrics ? metrics->layers_skipped : 0),
                (unsigned long long)(metrics ? metrics->tokens_saved : 0),
                (unsigned long long)decoder.scratch.activation_sum_precompute_calls,
                (unsigned long long)decoder.scratch.activation_sum_reuse_count,
                (unsigned long long)decoder.scratch.activation_sum_recompute_count,
                decoder.scratch.activation_sum_enabled ? "precomputed" : "recomputed",
                (unsigned long long)(metrics ? metrics->hypervsq2_logical_weight_bytes : 0),
                (unsigned long long)(metrics ? metrics->hypervsq2_logical_flops : 0),
                metrics ? metrics->hypervsq2_kernel_ms : 0.0,
                (unsigned long long)(metrics ? metrics->swiglu_calls : 0),
                (unsigned long long)(metrics ? metrics->swiglu_elements : 0),
                metrics ? metrics->swiglu_ms : 0.0,
                metrics ? metrics->hypervsq2_reductions_per_row : 0,
            metrics ? metrics->hypervsq2_reduction_mode : "Unavailable",
            (unsigned long long)(metrics ? metrics->hypervsq2_delayed_reduction_invocation_count : 0),
             (unsigned long long)(metrics ? metrics->logical_tensor_visits : 0),
                (unsigned long long)(metrics ? metrics->logical_repeated_tensor_accesses : 0),
                (unsigned long long)(metrics ? metrics->logical_tensors_skipped : 0),
                (unsigned long long)(metrics ? metrics->logical_embedding_bytes : 0),
                (unsigned long long)(metrics ? metrics->logical_attention_bytes : 0),
                (unsigned long long)(metrics ? metrics->logical_ffn_bytes : 0),
                (unsigned long long)(metrics ? metrics->logical_lm_head_bytes : 0),
                (unsigned long long)(metrics ? metrics->logical_other_weight_bytes : 0),
                (unsigned long long)(metrics ? metrics->logical_kv_bytes : 0),
                (unsigned long long)(metrics ? metrics->logical_activation_bytes : 0),
                (unsigned long long)(metrics ? metrics->logical_temporary_bytes : 0),
                qwn_runtime_backend_name(runtime_config.backend), runtime_config.context_size,
                runtime_config.max_tokens, runtime_config.seed, runtime_config.kv_cache_mode,
                metrics ? metrics->kv_cache_mode_actual : "Unavailable",
                metrics ? metrics->kv_cache_active : 0,
                metrics ? metrics->kv_cache_algorithm : "Unavailable",
                metrics ? metrics->kv_cache_kernel : "Unavailable",
                (unsigned long long)(metrics ? metrics->kv_cache_allocated_bytes : 0),
                (unsigned long long)(metrics ? metrics->kv_cache_kernel_count : 0),
                (unsigned long long)(metrics ? metrics->kv_cache_upload_bytes : 0),
                metrics ? metrics->kv_cache_kernel_ms : 0.0,
                metrics ? metrics->kv_cache_transfer_ms : 0.0,
                runtime_config.quantization, runtime_config.kernel, temperature, top_p);
    }
    free(ids);qwn_decoder_close(&decoder);return rc<0?1:0;
}
