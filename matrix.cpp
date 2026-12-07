#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

using namespace std;

// ป้องกัน Compiler ไม่ให้ตัดฟังก์ชัน Benchmark ทิ้ง
#if defined(_MSC_VER)
    #define NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    #define NOINLINE __attribute__((noinline))
#else
    #define NOINLINE
#endif

using Clock = chrono::steady_clock;

// ใช้เก็บผลลัพธ์เพื่อป้องกัน Compiler Optimize การคำนวณทิ้ง
volatile double globalSink = 0.0;

// =====================================================
// 1. Matrix Structure
// =====================================================

struct Matrix {
    int n;
    vector<double> data;

    explicit Matrix(int size = 0)
        : n(size),
          data(static_cast<size_t>(size) * size, 0.0) {}

    double& operator()(int row, int col) {
        return data[static_cast<size_t>(row) * n + col];
    }

    const double& operator()(int row, int col) const {
        return data[static_cast<size_t>(row) * n + col];
    }
};

// =====================================================
// 2. Generate Matrix
// =====================================================

// สร้าง Matrix ที่มีค่าเป็น Random
// และทำให้เป็น Diagonally Dominant
// เพื่อให้สามารถหา Inverse ได้อย่างเสถียร

Matrix generateMatrix(int n, unsigned int seed) {
    Matrix M(n);

    mt19937_64 rng(seed);
    uniform_real_distribution<double> dist(-0.5, 0.5);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {

            if (i == j) {
                M(i, j) = 1.5 + dist(rng) * 0.1;
            }
            else {
                M(i, j) = dist(rng) * (0.5 / n);
            }

        }
    }

    return M;
}

// =====================================================
// 3. Addition: A + B
// =====================================================

NOINLINE void addMatrix(
    const Matrix& A,
    const Matrix& B,
    Matrix& C
) {
    size_t total = A.data.size();

    for (size_t i = 0; i < total; i++) {
        C.data[i] = A.data[i] + B.data[i];
    }
}

// =====================================================
// 4. Subtraction: A - B
// =====================================================

NOINLINE void subtractMatrix(
    const Matrix& A,
    const Matrix& B,
    Matrix& C
) {
    size_t total = A.data.size();

    for (size_t i = 0; i < total; i++) {
        C.data[i] = A.data[i] - B.data[i];
    }
}

// =====================================================
// 5. Scalar Multiplication: A * Scalar
// =====================================================

NOINLINE void scalarMultiply(
    const Matrix& A,
    double scalar,
    Matrix& C
) {
    size_t total = A.data.size();

    for (size_t i = 0; i < total; i++) {
        C.data[i] = A.data[i] * scalar;
    }
}

// =====================================================
// 6. Transpose: A^T
// =====================================================

NOINLINE void transposeMatrix(
    const Matrix& A,
    Matrix& T
) {
    int n = A.n;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            T(j, i) = A(i, j);
        }
    }
}

// =====================================================
// 7. Matrix Multiplication: A * B
// =====================================================

// ใช้ Loop Order แบบ i-k-j
// ช่วยให้เข้าถึงข้อมูลใน Memory ได้ต่อเนื่อง

NOINLINE void multiplyAB(
    const Matrix& A,
    const Matrix& B,
    Matrix& C
) {
    int n = A.n;

    fill(C.data.begin(), C.data.end(), 0.0);

    for (int i = 0; i < n; i++) {

        double* cRow = C.data.data() + i * n;

        for (int k = 0; k < n; k++) {

            double aValue = A(i, k);
            const double* bRow = B.data.data() + k * n;

            for (int j = 0; j < n; j++) {
                cRow[j] += aValue * bRow[j];
            }
        }
    }
}

// =====================================================
// 8. Matrix Multiplication: A * B^T
// =====================================================

// BT คือ Matrix B ที่ถูก Transpose ไว้แล้ว
// คำนวณแบบ Dot Product ระหว่าง Row ของ A และ BT

NOINLINE void multiplyABT(
    const Matrix& A,
    const Matrix& BT,
    Matrix& C
) {
    int n = A.n;

    for (int i = 0; i < n; i++) {

        const double* aRow = A.data.data() + i * n;

        for (int j = 0; j < n; j++) {

            const double* btRow = BT.data.data() + j * n;

            double sum = 0.0;

            for (int k = 0; k < n; k++) {
                sum += aRow[k] * btRow[k];
            }

            C(i, j) = sum;
        }
    }
}

// =====================================================
// 9. Determinant
// =====================================================

// ใช้ Gaussian Elimination และ Partial Pivoting

NOINLINE double determinant(Matrix work) {

    int n = work.n;
    double det = 1.0;
    int sign = 1;

    for (int k = 0; k < n; k++) {

        // ค้นหา Pivot
        int pivot = k;

        for (int i = k + 1; i < n; i++) {
            if (abs(work(i, k)) > abs(work(pivot, k))) {
                pivot = i;
            }
        }

        // ตรวจสอบ Singular Matrix
        if (abs(work(pivot, k)) < 1e-14) {
            return 0.0;
        }

        // สลับแถว
        if (pivot != k) {

            for (int j = 0; j < n; j++) {
                swap(work(k, j), work(pivot, j));
            }

            sign *= -1;
        }

        double pivotValue = work(k, k);

        det *= pivotValue;

        // Elimination
        for (int i = k + 1; i < n; i++) {

            double factor = work(i, k) / pivotValue;

            work(i, k) = 0.0;

            for (int j = k + 1; j < n; j++) {
                work(i, j) -= factor * work(k, j);
            }
        }
    }

    return det * sign;
}

// =====================================================
// 10. Inverse Matrix
// =====================================================

// ใช้ Gauss-Jordan Elimination
// พร้อม Partial Pivoting

NOINLINE Matrix inverseMatrix(const Matrix& A) {

    int n = A.n;
    int width = 2 * n;

    // สร้าง Augmented Matrix [A | I]
    vector<double> aug(
        static_cast<size_t>(n) * width,
        0.0
    );

    // ใส่ A และ Identity Matrix
    for (int i = 0; i < n; i++) {

        for (int j = 0; j < n; j++) {
            aug[static_cast<size_t>(i) * width + j] = A(i, j);
        }

        aug[static_cast<size_t>(i) * width + n + i] = 1.0;
    }

    // Gauss-Jordan Elimination
    for (int k = 0; k < n; k++) {

        // ค้นหา Pivot
        int pivot = k;

        for (int i = k + 1; i < n; i++) {

            if (
                abs(aug[static_cast<size_t>(i) * width + k]) >
                abs(aug[static_cast<size_t>(pivot) * width + k])
            ) {
                pivot = i;
            }
        }

        double pivotValue =
            aug[static_cast<size_t>(pivot) * width + k];

        if (abs(pivotValue) < 1e-14) {
            throw runtime_error("Matrix is singular!");
        }

        // สลับแถว
        if (pivot != k) {

            for (int j = 0; j < width; j++) {
                swap(
                    aug[static_cast<size_t>(k) * width + j],
                    aug[static_cast<size_t>(pivot) * width + j]
                );
            }
        }

        // Normalize Pivot Row
        pivotValue = aug[static_cast<size_t>(k) * width + k];

        for (int j = k + 1; j < width; j++) {
            aug[static_cast<size_t>(k) * width + j] /= pivotValue;
        }

        aug[static_cast<size_t>(k) * width + k] = 1.0;

        // Eliminate Column
        for (int i = 0; i < n; i++) {

            if (i == k) {
                continue;
            }

            double factor = aug[static_cast<size_t>(i) * width + k];

            if (factor != 0.0) {

                aug[static_cast<size_t>(i) * width + k] = 0.0;

                for (int j = k + 1; j < width; j++) {

                    aug[static_cast<size_t>(i) * width + j] -=
                        factor *
                        aug[static_cast<size_t>(k) * width + j];
                }
            }
        }
    }

    // ดึง Matrix Inverse จากด้านขวาของ [I | A^-1]
    Matrix inverse(n);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {

            inverse(i, j) =
                aug[static_cast<size_t>(i) * width + n + j];
        }
    }

    return inverse;
}

// =====================================================
// 11. Benchmark Timer
// =====================================================

// คืนค่าเวลาเฉลี่ยต่อหนึ่งรอบ หน่วยเป็นวินาที

template <typename Function>
double benchmark(int repetitions, Function function) {

    auto start = Clock::now();

    for (int i = 0; i < repetitions; i++) {
        function();
    }

    auto stop = Clock::now();

    chrono::duration<double> elapsed = stop - start;

    return elapsed.count() / repetitions;
}

// =====================================================
// 12. Repetition Control
// =====================================================

// จำนวนรอบสำหรับ O(n^2) Operations

int repetitionsQuadratic(int n) {

    if (n <= 8)   return 10000;
    if (n <= 16)  return 5000;
    if (n <= 32)  return 2000;
    if (n <= 64)  return 500;
    if (n <= 128) return 100;
    if (n <= 256) return 20;
    if (n <= 512) return 5;

    return 2;
}

// จำนวนรอบสำหรับ O(n^3) Operations

int repetitionsCubic(int n) {

    if (n <= 8)   return 5000;
    if (n <= 16)  return 500;
    if (n <= 32)  return 50;
    if (n <= 64)  return 5;

    return 1;
}

// =====================================================
// 13. Checksum
// =====================================================

// อ่านค่าผลลัพธ์หลังจาก Benchmark เสร็จแล้ว
// ไม่รวมเวลา Checksum ในผลการจับเวลา

double checksum(const Matrix& M) {

    double sum = 0.0;

    for (double value : M.data) {
        sum += value;
    }

    return sum;
}

// =====================================================
// 14. Main Program
// =====================================================

int main() {

    vector<int> sizes = {
        3, 8, 16, 32, 64, 128, 256, 512, 1024
    };

    const double scalar = 2.5;

    cout << "\n";
    cout << "============================================================"
         << "============================================================\n";

    cout << "             MATRIX OPERATION PERFORMANCE BENCHMARK\n";

    cout << "============================================================"
         << "============================================================\n";

    cout << "Time Unit: Seconds (Average per iteration)\n\n";

    cout << right
         << setw(7)  << "N"
         << setw(9)  << "Rep2D"
         << setw(9)  << "Rep3D"
         << setw(12) << "Add(s)"
         << setw(12) << "Sub(s)"
         << setw(12) << "Scalar(s)"
         << setw(12) << "A*B(s)"
         << setw(12) << "A*BT(s)"
         << setw(12) << "Delta(s)"
         << setw(12) << "Trans(s)"
         << setw(12) << "Det(s)"
         << setw(12) << "Inv(s)"
         << "\n";

    cout << string(132, '-') << "\n";

    cout << scientific << setprecision(3);

    for (int n : sizes) {

        cout << "Testing Matrix " << n << "x" << n << " ...\n"
             << flush;

        // ---------------------------------------------
        // Generate Matrices
        // ---------------------------------------------

        Matrix A = generateMatrix(n, 12345 + n);
        Matrix B = generateMatrix(n, 67890 + n);

        Matrix BT(n);

        // เตรียม B Transpose ก่อนจับเวลา
        transposeMatrix(B, BT);

        // ---------------------------------------------
        // Prepare Result Matrices
        // ---------------------------------------------

        Matrix Cadd(n);
        Matrix Csub(n);
        Matrix Cscalar(n);
        Matrix Ctranspose(n);
        Matrix CAB(n);
        Matrix CABT(n);

        Matrix inverseResult(n);

        int rep2D = repetitionsQuadratic(n);
        int rep3D = repetitionsCubic(n);

        double detResult = 0.0;

        // ---------------------------------------------
        // Addition
        // ---------------------------------------------

        double timeAdd = benchmark(rep2D, [&]() {
            addMatrix(A, B, Cadd);
        });

        // ---------------------------------------------
        // Subtraction
        // ---------------------------------------------

        double timeSub = benchmark(rep2D, [&]() {
            subtractMatrix(A, B, Csub);
        });

        // ---------------------------------------------
        // Scalar Multiplication
        // ---------------------------------------------

        double timeScalar = benchmark(rep2D, [&]() {
            scalarMultiply(A, scalar, Cscalar);
        });

        // ---------------------------------------------
        // Matrix Multiplication A * B
        // ---------------------------------------------

        double timeAB = benchmark(rep3D, [&]() {
            multiplyAB(A, B, CAB);
        });

        // ---------------------------------------------
        // Matrix Multiplication A * B^T
        // ---------------------------------------------

        double timeABT = benchmark(rep3D, [&]() {
            multiplyABT(A, BT, CABT);
        });

        // ---------------------------------------------
        // Transpose
        // ---------------------------------------------

        double timeTranspose = benchmark(rep2D, [&]() {
            transposeMatrix(A, Ctranspose);
        });

        // ---------------------------------------------
        // Determinant
        // ---------------------------------------------

        double timeDet = benchmark(rep3D, [&]() {
            detResult = determinant(A);
        });

        // ---------------------------------------------
        // Inverse
        // ---------------------------------------------

        double timeInverse = benchmark(rep3D, [&]() {
            inverseResult = inverseMatrix(A);
        });

        // ---------------------------------------------
        // Prevent Compiler Optimization
        // ---------------------------------------------

        globalSink = globalSink
                   + checksum(Cadd)
                   + checksum(Csub)
                   + checksum(Cscalar)
                   + checksum(Ctranspose)
                   + checksum(CAB)
                   + checksum(CABT)
                   + checksum(inverseResult)
                   + detResult;

        // ---------------------------------------------
        // Calculate Time Difference
        // ---------------------------------------------

        double timeDifference = abs(timeAB - timeABT);

        // ---------------------------------------------
        // Print Results
        // ---------------------------------------------

        cout << right
             << setw(7)  << n
             << setw(9)  << rep2D
             << setw(9)  << rep3D
             << setw(12) << timeAdd
             << setw(12) << timeSub
             << setw(12) << timeScalar
             << setw(12) << timeAB
             << setw(12) << timeABT
             << setw(12) << timeDifference
             << setw(12) << timeTranspose
             << setw(12) << timeDet
             << setw(12) << timeInverse
             << "\n";

        cout << flush;
    }

    cout << string(132, '-') << "\n";

    cout << "\nBenchmark Completed!\n";

    cout << "Multiplication Delta = |Time(A*B) - Time(A*BT)|\n";

    cout << "All times are average seconds per iteration.\n";

    return 0;
}
