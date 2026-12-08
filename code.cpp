#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <cblas.h>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>

// ============================================================================
// 1. CASO BASE CUSTOMIZADO COM THREADS
// ============================================================================
template <typename T>
void custom_threaded_gemm(const T *A, int lda, const T *B, int ldb, T *C, int ldc, int m, int n, int k) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        for (int k_idx = 0; k_idx < k; ++k_idx) {
            T a_val = A[(long)i * lda + k_idx];
            #pragma omp simd
            for (int j = 0; j < n; ++j) {
                C[(long)i * ldc + j] += a_val * B[(long)k_idx * ldb + j];
            }
        }
    }
}

inline void base_gemm(const float *A, int lda, const float *B, int ldb, float *C, int ldc, int m, int n, int k) {
    custom_threaded_gemm(A, lda, B, ldb, C, ldc, m, n, k);
}

inline void base_gemm(const double *A, int lda, const double *B, int ldb, double *C, int ldc, int m, int n, int k) {
    custom_threaded_gemm(A, lda, B, ldb, C, ldc, m, n, k);
}

// Multiplicação de referência usando OpenBLAS / CBLAS
inline void reference_gemm(const float *A, const float *B, float *C_ref, int dim) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                dim, dim, dim, 1.0f, A, dim, B, dim, 0.0f, C_ref, dim);
}

inline void reference_gemm(const double *A, const double *B, double *C_ref, int dim) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                dim, dim, dim, 1.0, A, dim, B, dim, 0.0, C_ref, dim);
}

// ============================================================================
// 2. FUNÇÃO PARA VERIFICAÇÃO DE RESULTADOS
// ============================================================================
template <typename T>
bool verificar_resultado(const T *C, const T *C_ref, int dim, T tol) {
    long total = (long)dim * dim;
    for (long i = 0; i < total; i++) {
        T diff = std::abs(C[i] - C_ref[i]);
        T rel_err = diff / (std::abs(C_ref[i]) + (T)1e-8);
        if (rel_err > tol && diff > tol) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// 3. FUNÇÕES AUXILIARES: CRIAÇÃO EXPLÍCITA DE BLOCOS (CÓPIA)
// ============================================================================

// Cria uma NOVA matriz contígua (rows x cols, ld = cols) com a cópia do bloco
// que começa em 'src' dentro de uma matriz com leading dimension 'lds'.
template <typename T>
T *criar_bloco(const T *src, int lds, int rows, int cols) {
    T *blk = (T *)malloc((size_t)rows * cols * sizeof(T));
    if (!blk && rows > 0 && cols > 0) {
        fprintf(stderr, "Falha de alocacao do bloco %d x %d\n", rows, cols);
        exit(1);
    }
    #pragma omp parallel for schedule(static) if((long)rows * cols >= 16384)
    for (int i = 0; i < rows; ++i)
        memcpy(blk + (long)i * cols, src + (long)i * lds, (size_t)cols * sizeof(T));
    return blk;
}

// Copia o bloco de resultado (rows x cols, ld = cols) de volta para a posição
// correspondente dentro da matriz C (leading dimension 'ldd').
template <typename T>
void devolver_bloco(const T *blk, T *dst, int ldd, int rows, int cols) {
    #pragma omp parallel for schedule(static) if((long)rows * cols >= 16384)
    for (int i = 0; i < rows; ++i)
        memcpy(dst + (long)i * ldd, blk + (long)i * cols, (size_t)cols * sizeof(T));
}

// ============================================================================
// 4. FUNÇÃO RECURSIVA DIVIDIR E CONQUISTAR COM BLOCOS EXPLÍCITOS
// ============================================================================
template <typename T>
void dgemm_submatrix(
    const T *A, int lda, const T *B, int ldb, T *C, int ldc,
    int m, int n, int k, int k_threshold)
{
    if (m <= k_threshold || n <= k_threshold || k <= k_threshold) {
        base_gemm(A, lda, B, ldb, C, ldc, m, n, k);
        return;
    }

    int m2 = m / 2, n2 = n / 2, k2 = k / 2;
    int m1 = m - m2, n1 = n - n2, k1 = k - k2;   // tamanhos dos blocos "2" (podem ter +1)

    // ---- Criação explícita das 12 submatrizes (novas matrizes contíguas) ----
    T *A11 = criar_bloco(A,                         lda, m2, k2);
    T *A12 = criar_bloco(A + k2,                    lda, m2, k1);
    T *A21 = criar_bloco(A + (long)m2 * lda,        lda, m1, k2);
    T *A22 = criar_bloco(A + (long)m2 * lda + k2,   lda, m1, k1);

    T *B11 = criar_bloco(B,                         ldb, k2, n2);
    T *B12 = criar_bloco(B + n2,                    ldb, k2, n1);
    T *B21 = criar_bloco(B + (long)k2 * ldb,        ldb, k1, n2);
    T *B22 = criar_bloco(B + (long)k2 * ldb + n2,   ldb, k1, n1);

    // Blocos de C também são matrizes novas (preservam o conteúdo atual de C,
    // mantendo a semântica de acumulação C += A*B)
    T *C11 = criar_bloco(C,                         ldc, m2, n2);
    T *C12 = criar_bloco(C + n2,                    ldc, m2, n1);
    T *C21 = criar_bloco(C + (long)m2 * ldc,        ldc, m1, n2);
    T *C22 = criar_bloco(C + (long)m2 * ldc + n2,   ldc, m1, n1);

    // ---- Produtos de blocos (cada bloco tem ld = número de colunas) ----
    dgemm_submatrix(A11, k2, B11, n2, C11, n2, m2, n2, k2, k_threshold);
    dgemm_submatrix(A12, k1, B21, n2, C11, n2, m2, n2, k1, k_threshold);

    dgemm_submatrix(A11, k2, B12, n1, C12, n1, m2, n1, k2, k_threshold);
    dgemm_submatrix(A12, k1, B22, n1, C12, n1, m2, n1, k1, k_threshold);

    dgemm_submatrix(A21, k2, B11, n2, C21, n2, m1, n2, k2, k_threshold);
    dgemm_submatrix(A22, k1, B21, n2, C21, n2, m1, n2, k1, k_threshold);

    dgemm_submatrix(A21, k2, B12, n1, C22, n1, m1, n1, k2, k_threshold);
    dgemm_submatrix(A22, k1, B22, n1, C22, n1, m1, n1, k1, k_threshold);

    // ---- Reconstrução de C a partir dos blocos de resultado ----
    devolver_bloco(C11, C,                       ldc, m2, n2);
    devolver_bloco(C12, C + n2,                  ldc, m2, n1);
    devolver_bloco(C21, C + (long)m2 * ldc,      ldc, m1, n2);
    devolver_bloco(C22, C + (long)m2 * ldc + n2, ldc, m1, n1);

    free(A11); free(A12); free(A21); free(A22);
    free(B11); free(B12); free(B21); free(B22);
    free(C11); free(C12); free(C21); free(C22);
}

template <typename T>
void gemm_divide_and_conquer(const T *A, const T *B, T *C, int dim, int k_c) {
    dgemm_submatrix(A, dim, B, dim, C, dim, dim, dim, dim, k_c);
}

// ============================================================================
// 5. BENCHMARK COMPLETO (SOLUÇÃO PRÓPRIA VS CBLAS)
// ============================================================================
template <typename T>
void executar_benchmark(std::ofstream &csv_file, const char* nome_tipo, const char* nome_funcao_cblas, int dim, const int *vetor_kc, int num_kc, T tol) {
    long total_elementos = (long)dim * dim;
    int num_threads_original = omp_get_max_threads();

    size_t bytes = (((size_t)total_elementos * sizeof(T) + 63) / 64) * 64;  // múltiplo de 64 (exigência do aligned_alloc)
    T *A = (T *)aligned_alloc(64, bytes);
    T *B = (T *)aligned_alloc(64, bytes);
    T *C = (T *)aligned_alloc(64, bytes);
    T *C_ref = (T *)aligned_alloc(64, bytes);

    srand(42);
    for (long i = 0; i < total_elementos; i++) A[i] = (T)(rand() % 100) / 10.0;
    srand(2026);
    for (long i = 0; i < total_elementos; i++) B[i] = (T)(rand() % 100) / 10.0;

    // ------------------------------------------------------------------------
    // MEDIÇÃO DO CBLAS (cblas_sgemm / cblas_dgemm)
    // ------------------------------------------------------------------------
    omp_set_num_threads(num_threads_original);
    for (long j = 0; j < total_elementos; j++) C_ref[j] = (T)0;

    double t_start_cblas = omp_get_wtime();
    reference_gemm(A, B, C_ref, dim);
    double t_cblas = omp_get_wtime() - t_start_cblas;
    double gflops_cblas = ((2.0 * (double)dim * (double)dim * (double)dim) / t_cblas) / 1e9;

    printf("\n-------------------------------------------------------------------------------------------------------------------------------\n");
    printf(" Tipo: %-6s | Matriz: %d x %d | Threads ativas (P): %d | Ref CBLAS: %s\n", nome_tipo, dim, dim, num_threads_original, nome_funcao_cblas);
    printf(" Desempenho %s: Tempo = %.4f s | GFLOPS = %.2f\n", nome_funcao_cblas, t_cblas, gflops_cblas);
    printf("-------------------------------------------------------------------------------------------------------------------------------\n");
    printf("%-8s | %-10s | %-12s | %-12s | %-12s | %-10s | %-11s | %-8s\n",
           "k_c", "Tempo (s)", "GFLOPS", "T_1 (1 thd)", "Overhead (s)", "Speedup", "Eficiencia", "Status");
    printf("-------------------------------------------------------------------------------------------------------------------------------\n");

    for (int i = 0; i < num_kc; i++) {
        int k_c = vetor_kc[i];
        if (k_c > dim) continue;

        // 1. Tempo Sequencial Real T_1 (1 thread)
        omp_set_num_threads(1);
        for (long j = 0; j < total_elementos; j++) C[j] = (T)0;

        double t_start_seq = omp_get_wtime();
        gemm_divide_and_conquer(A, B, C, dim, k_c);
        double T_1 = omp_get_wtime() - t_start_seq;

        // 2. Tempo Paralelo T_P (todas as threads)
        omp_set_num_threads(num_threads_original);
        for (long j = 0; j < total_elementos; j++) C[j] = (T)0;

        double t_start_par = omp_get_wtime();
        gemm_divide_and_conquer(A, B, C, dim, k_c);
        double T_P = omp_get_wtime() - t_start_par;

        // 3. Validação do resultado contra a referência CBLAS
        bool status_ok = verificar_resultado(C, C_ref, dim, tol);

        // 4. Métricas
        double gflops = ((2.0 * (double)dim * (double)dim * (double)dim) / T_P) / 1e9;
        double speedup = T_1 / T_P;
        double eficiencia = speedup / num_threads_original;
        double overhead = (num_threads_original * T_P) - T_1;

        // Exibe na tela
        printf("%-8d | %-10.4f | %-12.2f | %-12.4f | %-12.4f | %-10.2fx | %-10.2f%% | %-8s\n",
               k_c, T_P, gflops, T_1, overhead, speedup, eficiencia * 100.0, status_ok ? "OK" : "ERRO");

        // Salva no arquivo CSV, incluindo a função de referência utilizada
        csv_file << nome_tipo << "," << dim << "," << k_c << "," << num_threads_original << ","
                 << T_P << "," << T_1 << "," << gflops << "," << overhead << ","
                 << speedup << "," << eficiencia << "," << nome_funcao_cblas << ","
                 << t_cblas << "," << gflops_cblas << "," << (status_ok ? "OK" : "ERRO") << "\n";
    }

    free(A); free(B); free(C); free(C_ref);
}

// ============================================================================
// 6. MAIN
// ============================================================================
int main(int argc, char *argv[]) {
    std::ofstream csv_file("resultados_benchmark.csv");
    if (!csv_file.is_open()) {
        std::cerr << "Erro ao criar o arquivo CSV!" << std::endl;
        return 1;
    }

    csv_file << "tipo_dado,dimensao,k_c,threads,tempo_paralelo_s,tempo_seq_s,gflops,overhead_s,speedup,eficiencia,funcao_referencia_cblas,tempo_cblas_s,gflops_cblas,status\n";

    int vetor_kc[11] = {64, 96, 128, 192, 256, 384, 512, 1000, 2000, 3000, 4000};
    int tamanhos_matriz[4] = {1000, 2000, 3000, 4000};

    printf("\n=====================================================================================================================\n");
    printf("         INICIANDO BENCHMARK COMPLETO (ALL CASES, ALL K_C & CBLAS COMPARES)\n");
    printf("=====================================================================================================================\n");

    for (int t = 0; t < 4; t++) {
        int dim = tamanhos_matriz[t];

        printf("\n=====================================================================================================================\n");
        printf("                                INICIANDO TESTES PARA MATRIZ %d x %d\n", dim, dim);
        printf("=====================================================================================================================\n");

        executar_benchmark<float>(csv_file, "float", "cblas_sgemm", dim, vetor_kc, 11, 1e-3f);
        executar_benchmark<double>(csv_file, "double", "cblas_dgemm", dim, vetor_kc, 11, 1e-7);
    }

    csv_file.close();
    printf("\n=====================================================================================================================\n");
    printf(" Resultados salvos com sucesso no arquivo CSV: resultados_benchmark.csv\n");
    printf("=====================================================================================================================\n");

    return 0;
}