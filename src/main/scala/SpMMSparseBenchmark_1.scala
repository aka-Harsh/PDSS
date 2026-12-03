import org.apache.spark.{SparkConf, SparkContext}
import operations.SpMMSparse
import common.{COOEntry, DataLoaders}

object SpMMSparseBenchmark {
  
  def main(args: Array[String]): Unit = {
    
    println("=" * 70)
    println("SpMM SPARSE BENCHMARK (Sparse × Sparse Matrix Multiplication)")
    println("=" * 70)
    
    val conf = new SparkConf()
      .setAppName("SpMMSparseBenchmark")
      .setMaster("local[*]")
    
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    
    try {
      
      println("\n>>> Test 1: Small Sparse Matrices (100×100)")
      testSpMMSparse(sc, 100, 100, 100, 0.05, "small")
      
  
      println("\n>>> Test 2: Medium Sparse Matrices (500×500)")
      testSpMMSparse(sc, 500, 500, 500, 0.02, "medium")
      
 
      println("\n>>> Test 3: Rectangular Matrices (1000×200 × 200×500)")
      testRectangular(sc)
      
    } finally {
      sc.stop()
    }
  }
  
  def testSpMMSparse(
    sc: SparkContext,
    m: Int,
    n: Int,
    p: Int,
    density: Double,
    testName: String
  ): Unit = {
    
    println(s"\nGenerating test matrices...")
    println(s"A: $m × $n, density: ${density * 100}%")
    println(s"B: $n × $p, density: ${density * 100}%")
    
    
    val matrixA = generateSparseMatrix(sc, m, n, density, seed = 42)
    val matrixB = generateSparseMatrix(sc, n, p, density, seed = 123)
    
    val nnzA = matrixA.count()
    val nnzB = matrixB.count()
    
    println(f"Matrix A: $nnzA non-zeros")
    println(f"Matrix B: $nnzB non-zeros")
    
     
    println("\nWarming up...")
    SpMMSparse.multiply(matrixA, matrixB, m, n, p).count()
    
   
    println("\n--- Basic SpMM Sparse ---")
    val start1 = System.nanoTime()
    val result1 = SpMMSparse.multiply(matrixA, matrixB, m, n, p)
    val nnzResult1 = result1.count()
    val time1 = (System.nanoTime() - start1) / 1e9
    
    println(f"Execution time: $time1%.4f seconds")
    println(f"Result: $m × $p with $nnzResult1 non-zeros")
    println(f"Result density: ${nnzResult1.toDouble / (m.toLong * p) * 100}%.4f%%")
    
 
    println("\n--- Optimized SpMM Sparse (Co-partitioning) ---")
    val start2 = System.nanoTime()
    val result2 = SpMMSparse.multiplyOptimized(matrixA, matrixB, m, n, p, numPartitions = 8)
    val nnzResult2 = result2.count()
    val time2 = (System.nanoTime() - start2) / 1e9
    
    println(f"Execution time: $time2%.4f seconds")
    println(f"Result: $m × $p with $nnzResult2 non-zeros")
    println(f"Speedup: ${time1 / time2}%.2fx")
    
 
    val diff = math.abs(nnzResult1 - nnzResult2)
    if (diff == 0) {
      println("✓ Results match!")
    } else {
      println(s"⚠ Results differ by $diff non-zeros")
    }
    
    SpMMSparse.analyzeResult(result2, m, p)
  }
  
  def testRectangular(sc: SparkContext): Unit = {
    val m = 1000
    val n = 200
    val p = 500
    val density = 0.01
    
    println(s"\nGenerating rectangular matrices...")
    println(s"A: $m × $n (tall), B: $n × $p (wide)")
    
    val matrixA = generateSparseMatrix(sc, m, n, density, 42)
    val matrixB = generateSparseMatrix(sc, n, p, density, 123)
    
    println(f"A: ${matrixA.count()} non-zeros")
    println(f"B: ${matrixB.count()} non-zeros")
    
    val start = System.nanoTime()
    val result = SpMMSparse.multiplyOptimized(matrixA, matrixB, m, n, p)
    val nnz = result.count()
    val time = (System.nanoTime() - start) / 1e9
    
    println(f"\nResult: $m × $p with $nnz non-zeros")
    println(f"Execution time: $time%.4f seconds")
    println(f"Result density: ${nnz.toDouble / (m.toLong * p) * 100}%.4f%%")
  }
  
  def generateSparseMatrix(
    sc: SparkContext,
    rows: Int,
    cols: Int,
    density: Double,
    seed: Long
  ): org.apache.spark.rdd.RDD[COOEntry] = {
    
    val random = new scala.util.Random(seed)
    val numNonZeros = (rows * cols * density).toInt
    
    val entries = (0 until numNonZeros).map { _ =>
      COOEntry(
        random.nextInt(rows),
        random.nextInt(cols),
        random.nextDouble() * 10
      )
    }
    
    sc.parallelize(entries)
  }
}