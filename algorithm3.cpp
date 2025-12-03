#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>

class Matrix {
private:
    std::vector<std::vector<int>> data;
    int size;

public:
    Matrix(int n) : size(n), data(n, std::vector<int>(n, 0)) {}
    
    Matrix(int n, bool random) : size(n), data(n, std::vector<int>(n, 0)) {
        if (random) {
            initializeRandom();
        }
    }
    
    void initializeRandom() {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dis(1, 10);
        
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j < size; ++j) {
                data[i][j] = dis(gen);
            }
        }
    }
    
    void print() const {
        if (size > 8) {
            std::cout << "矩阵太大，只显示前4x4部分:" << std::endl;
            for (int i = 0; i < std::min(4, size); ++i) {
                for (int j = 0; j < std::min(4, size); ++j) {
                    std::cout << std::setw(4) << data[i][j] << " ";
                }
                std::cout << std::endl;
            }
        } else {
            for (int i = 0; i < size; ++i) {
                for (int j = 0; j < size; ++j) {
                    std::cout << std::setw(4) << data[i][j] << " ";
                }
                std::cout << std::endl;
            }
        }
    }
    
    bool operator==(const Matrix& other) const {
        if (size != other.size) return false;
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j < size; ++j) {
                if (data[i][j] != other.data[i][j]) return false;
            }
        }
        return true;
    }
    
    int getSize() const { return size; }

    // 常规矩阵乘法 - O(n^3)
    static Matrix multiplyRegular(const Matrix& A, const Matrix& B) {
        int n = A.size;
        Matrix result(n);
        
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) {
                    result.data[i][j] += A.data[i][k] * B.data[k][j];
                }
            }
        }
        return result;
    }
    
    // 分治法矩阵乘法
    static Matrix multiplyDivideConquer(const Matrix& A, const Matrix& B) {
        int n = A.size;
        Matrix result(n);
        multiplyDivideConquerRecursive(A, B, result, 0, 0, 0, 0, n);
        return result;
    }
    
private:
    static void multiplyDivideConquerRecursive(const Matrix& A, const Matrix& B, Matrix& C,
                                              int aRow, int aCol, int bRow, int bCol, int size) {
        if (size <= 32) { // 基础情况：当矩阵较小时使用常规乘法
            for (int i = 0; i < size; ++i) {
                for (int j = 0; j < size; ++j) {
                    for (int k = 0; k < size; ++k) {
                        C.data[aRow + i][bCol + j] += 
                            A.data[aRow + i][aCol + k] * B.data[bRow + k][bCol + j];
                    }
                }
            }
            return;
        }
        
        int half = size / 2;
        
        // 分块计算 C11 = A11*B11 + A12*B21
        multiplyDivideConquerRecursive(A, B, C, aRow, aCol, bRow, bCol, half);
        multiplyDivideConquerRecursive(A, B, C, aRow, aCol + half, bRow + half, bCol, half);
        
        // 分块计算 C12 = A11*B12 + A12*B22
        multiplyDivideConquerRecursive(A, B, C, aRow, aCol, bRow, bCol + half, half);
        multiplyDivideConquerRecursive(A, B, C, aRow, aCol + half, bRow + half, bCol + half, half);
        
        // 分块计算 C21 = A21*B11 + A22*B21
        multiplyDivideConquerRecursive(A, B, C, aRow + half, aCol, bRow, bCol, half);
        multiplyDivideConquerRecursive(A, B, C, aRow + half, aCol + half, bRow + half, bCol, half);
        
        // 分块计算 C22 = A21*B12 + A22*B22
        multiplyDivideConquerRecursive(A, B, C, aRow + half, aCol, bRow, bCol + half, half);
        multiplyDivideConquerRecursive(A, B, C, aRow + half, aCol + half, bRow + half, bCol + half, half);
    }
};

// 性能测试函数
void performanceTest() {
    std::vector<int> sizes = {64, 128, 256, 512};
    
    std::cout << "性能测试结果:" << std::endl;
    std::cout << std::setw(8) << "矩阵大小" 
              << std::setw(15) << "常规方法(ms)" 
              << std::setw(15) << "分治法(ms)" 
              << std::setw(15) << "加速比" << std::endl;
    std::cout << std::string(53, '-') << std::endl;
    
    for (int n : sizes) {
        Matrix A(n, true);
        Matrix B(n, true);
        
        // 测试常规方法
        auto start1 = std::chrono::high_resolution_clock::now();
        Matrix result1 = Matrix::multiplyRegular(A, B);
        auto end1 = std::chrono::high_resolution_clock::now();
        auto duration1 = std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1);
        
        // 测试分治法
        auto start2 = std::chrono::high_resolution_clock::now();
        Matrix result2 = Matrix::multiplyDivideConquer(A, B);
        auto end2 = std::chrono::high_resolution_clock::now();
        auto duration2 = std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start2);
        
        // 验证结果一致性
        if (!(result1 == result2)) {
            std::cout << "错误：两种方法结果不一致！" << std::endl;
            return;
        }
        
        double speedup = static_cast<double>(duration1.count()) / duration2.count();
        
        std::cout << std::setw(8) << n << "x" << n
                  << std::setw(15) << duration1.count()
                  << std::setw(15) << duration2.count()
                  << std::setw(15) << std::fixed << std::setprecision(2) << speedup << std::endl;
    }
}

// 计算量分析函数
void computationalAnalysis() {
    std::cout << "\n计算量分析:" << std::endl;
    std::cout << std::setw(8) << "矩阵大小" 
              << std::setw(20) << "常规方法O(n^3)" 
              << std::setw(20) << "分治法O(n^3)" 
              << std::setw(15) << "理论复杂度" << std::endl;
    std::cout << std::string(63, '-') << std::endl;
    
    std::vector<int> sizes = {2, 4, 8, 16, 32, 64, 128, 256};
    
    for (int n : sizes) {
        long long regularOps = n * n * n; // 常规方法：n^3 次乘法
        long long divideConquerOps = 8 * (n/2) * (n/2) * (n/2); // 分治法：8T(n/2)
        
        std::cout << std::setw(8) << n << "x" << n
                  << std::setw(20) << regularOps
                  << std::setw(20) << divideConquerOps
                  << std::setw(15) << "O(n^3)" << std::endl;
    }
}

int main() {
    std::cout << "矩阵乘法实现与性能分析" << std::endl;
    std::cout << "======================" << std::endl;
    
    // 演示小矩阵乘法
    std::cout << "\n1. 小矩阵乘法演示 (4x4):" << std::endl;
    
    Matrix A(4, true);
    Matrix B(4, true);
    
    std::cout << "矩阵 A:" << std::endl;
    A.print();
    std::cout << "\n矩阵 B:" << std::endl;
    B.print();
    
    // 常规方法
    auto start1 = std::chrono::high_resolution_clock::now();
    Matrix result1 = Matrix::multiplyRegular(A, B);
    auto end1 = std::chrono::high_resolution_clock::now();
    auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start1);
    
    std::cout << "\n常规方法结果:" << std::endl;
    result1.print();
    std::cout << "计算时间: " << duration1.count() << " 微秒" << std::endl;
    
    // 分治法
    auto start2 = std::chrono::high_resolution_clock::now();
    Matrix result2 = Matrix::multiplyDivideConquer(A, B);
    auto end2 = std::chrono::high_resolution_clock::now();
    auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2);
    
    std::cout << "\n分治法结果:" << std::endl;
    result2.print();
    std::cout << "计算时间: " << duration2.count() << " 微秒" << std::endl;
    
    // 验证结果一致性
    if (result1 == result2) {
        std::cout << "\n✓ 两种方法结果一致" << std::endl;
    } else {
        std::cout << "\n✗ 两种方法结果不一致" << std::endl;
    }
    
    // 性能测试
    performanceTest();
    
    // 计算量分析
    computationalAnalysis();
    
    // 复杂度分析总结
    std::cout << "\n复杂度分析总结:" << std::endl;
    std::cout << "1. 常规矩阵乘法: O(n^3)" << std::endl;
    std::cout << "   - 乘法次数: n^3" << std::endl;
    std::cout << "   - 加法次数: n^2*(n-1)" << std::endl;
    std::cout << "   - 总操作数: 2n^3 - n^2" << std::endl;
    
    std::cout << "\n2. 分治法矩阵乘法: O(n^3)" << std::endl;
    std::cout << "   - 递归关系: T(n) = 8T(n/2) + O(n^2)" << std::endl;
    std::cout << "   - 通过主定理: T(n) = O(n^3)" << std::endl;
    std::cout << "   - 实际常数因子比常规方法大" << std::endl;
    
    std::cout << "\n3. 性能分析:" << std::endl;
    std::cout << "   - 分治法由于递归开销，在小矩阵上可能较慢" << std::endl;
    std::cout << "   - 设置阈值可以优化性能" << std::endl;
    std::cout << "   - 分治法为更高级算法（如Strassen）奠定基础" << std::endl;
    
    return 0;
}