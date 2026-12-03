import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.SparkSession
import benchmarks._
import tensor.{TensorFormats, MTTKRP}
import common.DataLoaders
import operations.RawBaseline
object BenchmarkRunner {
  
  def main(args: Array[String]): Unit = {
    
    val testSuite = args.headOption.getOrElse("all")
    
    println("=" * 70)
    println("PDSS BENCHMARK SUITE - Section 5: Performance Evaluation")
    println("=" * 70)
    
    testSuite match {
      case "microbench" => runWithContext(runMicrobenchmarks)
      case "scalability" => runScalability()  // Special case - no context needed
      case "ablation" => runWithContext((sc, spark) => runAblation(sc))
      case "pagerank" => runWithContext((sc, spark) => runPageRank(sc))
      case "algebraic" => runWithContext((sc, spark) => runAlgebraic(sc))
      case "spmmsparse" => runWithContext(runSpMMSparse)  // Updated
      case "mttkrp" => runWithContext(runMTTKRP)
      case "raw" => runWithContext(runRawBaseline)              // NEW
      case "spmmopt" => runWithContext(runSpMMOptimized)
      case "all" => runAllBenchmarks()
      case _ => 
        println(s"Unknown test suite: $testSuite")
        printUsage()
    }
  }

  def runRawBaseline(sc: SparkContext, spark: SparkSession): Unit = {  // ADDED spark parameter
    println("[info] >>> Running Raw Baseline Benchmarks (No Optimizations)")
    
    // Load test data
    val (matrix, numRows, numCols, nnz) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/large/sparse_matrix_large.mtx") 
    val denseVector = Array.fill(numCols)(1.0)
    
    println(s"[info] Loaded sparse matrix: $numRows x $numCols with $nnz non-zeros")
    
    println("=" * 70)
    println("RAW BASELINE BENCHMARKS - ALL 5 OPERATIONS")
    println("=" * 70)
    
  
    println("\n[info] === 1. Raw SpMV Dense (No Broadcast) ===")
    println(s"[info] Matrix: ${numRows}×${numCols}, $nnz non-zeros")
    
    val startSpMVDense = System.nanoTime()
    val resultSpMVDense = RawBaseline.rawSpMV(matrix, denseVector, sc)
    val countSpMVDense = resultSpMVDense.count()
    val timeSpMVDense = (System.nanoTime() - startSpMVDense) / 1e9
    
    println(f"[info] Raw SpMV Dense: $timeSpMVDense%.4f seconds")
    println(f"[info] Result: $countSpMVDense elements")
 
    println("\n[info] === 2. Raw SpMV Sparse (No Broadcast) ===")
 
    val sparseVectorData = (0 until numCols).filter(_ % 10 == 0).map(i => (i, 1.0))
    val sparseVector = sc.parallelize(sparseVectorData)
    
    println(s"[info] Sparse vector: ${sparseVectorData.length} non-zeros (${sparseVectorData.length * 100.0 / numCols}%.1f%% density)")
    
    val startSpMVSparse = System.nanoTime()
    val resultSpMVSparse = RawBaseline.rawSpMV(matrix, denseVector, sc)
    val countSpMVSparse = resultSpMVSparse.count()
    val timeSpMVSparse = (System.nanoTime() - startSpMVSparse) / 1e9
    
    println(f"[info] Raw SpMV Sparse: $timeSpMVSparse%.4f seconds")
    println(f"[info] Result: $countSpMVSparse elements")
    
 
    println("\n[info] === 3. Raw SpMM Dense (No Optimization) ===")
    
    val numColsB = 10
    val denseMatrix = sc.parallelize(
      (0 until numCols).map(i => (i, Array.fill(numColsB)(1.0)))
    )
    
    println(s"[info] Dense matrix B: ${numCols}×${numColsB}")
    
    val startSpMMDense = System.nanoTime()
    val resultSpMMDense = RawBaseline.rawSpMMDense(matrix, denseMatrix, numColsB)
    val nnzSpMMDense = resultSpMMDense.count()
    val timeSpMMDense = (System.nanoTime() - startSpMMDense) / 1e9
    
    println(f"[info] Raw SpMM Dense: $timeSpMMDense%.4f seconds")
    println(f"[info] Result: ${numRows}×${numColsB} with $nnzSpMMDense non-zeros")
    
 
    println("\n[info] === 4. Raw SpMM Sparse (No Co-partitioning) ===")
    
    val (matrixB, _, _, nnzB) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/large/sparse_matrix_large.mtx")
    
    println(s"[info] Matrix A: ${numRows}×${numCols}, $nnz non-zeros")
    println(s"[info] Matrix B: ${numCols}×${numCols}, $nnzB non-zeros")
    
    val startSpMMSparse = System.nanoTime()
    val resultSpMMSparse = RawBaseline.rawSpMMSparse(
      matrix, matrixB, numRows, numCols, numCols
    )
    val nnzSpMMSparse = resultSpMMSparse.count()
    val timeSpMMSparse = (System.nanoTime() - startSpMMSparse) / 1e9
    
    println(f"[info] Raw SpMM Sparse: $timeSpMMSparse%.4f seconds")
    println(f"[info] Result: ${numRows}×${numCols} with $nnzSpMMSparse non-zeros")
    
  
    println("\n[info] === 5. Raw MTTKRP (No Broadcast) ===")
    
    val dims = (100, 100, 100)
    val rank = 5
    val density = 0.30
    
    println(s"[info] Tensor: ${dims._1}×${dims._2}×${dims._3}")
    println(s"[info] Rank: $rank, Density: ${density * 100}%.0f%%")
    
    val tensorData = TensorFormats.generateRandomSparseTensor(dims, density)
    val tensor = sc.parallelize(tensorData)
    
    val factorB = TensorFormats.generateRandomFactorMatrix(dims._2, rank, seed = 2)
    val factorC = TensorFormats.generateRandomFactorMatrix(dims._3, rank, seed = 3)
    
    println(s"[info] Generated ${tensorData.length} non-zeros")
    
    val startMTTKRP = System.nanoTime()
    val resultMTTKRP = RawBaseline.rawMTTKRP(tensor, factorB, factorC, sc)
    val timeMTTKRP = (System.nanoTime() - startMTTKRP) / 1e9
    
    println(f"[info] Raw MTTKRP: $timeMTTKRP%.4f seconds")
    println(f"[info] Result: ${dims._1}×${rank} factor matrix")
 
    println("\n" + "=" * 70)
    println("RAW BASELINE SUMMARY")
    println("=" * 70)
    println(f"1. SpMV Dense:      $timeSpMVDense%.4f seconds")
    println(f"2. SpMV Sparse:     $timeSpMVSparse%.4f seconds")
    println(f"3. SpMM Dense:      $timeSpMMDense%.4f seconds")
    println(f"4. SpMM Sparse:     $timeSpMMSparse%.4f seconds")
    println(f"5. MTTKRP:          $timeMTTKRP%.4f seconds")
    println("=" * 70)
    println("[info] These are PURE BASELINE times with NO optimizations:")
    println("[info]   - No broadcast variables")
    println("[info]   - No format conversion (CSR/CSF)")
    println("[info]   - No co-partitioning")
    println("[info]   - No caching")
    println("[info] All optimized implementations should beat these times!")
    println("=" * 70)
  }

  def runSpMMOptimized(sc: SparkContext, spark: SparkSession): Unit = {
    println("\n>>> Running SpMM Optimized Benchmarks (CSR/CSC)")
    
    import operations.{SpMMDenseCSR, SpMMSparseOptimized}
    import common.DataLoaders
    
    
    val (matrixA, numRows, numCols, nnzA) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/large/sparse_matrix_large.mtx")
    
    val (matrixB, _, _, nnzB) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/large/sparse_matrix_large.mtx")
    
    println(f"\n=== SpMM Sparse with CSR+CSC ===")
    println(f"Matrix A: $numRows×$numCols, $nnzA non-zeros")
    println(f"Matrix B: $numCols×$numCols, $nnzB non-zeros")
    
 
    val start = System.nanoTime()
    val result = SpMMSparseOptimized.multiplyCSR_CSC(
      matrixA, matrixB, numRows, numCols, numCols
    )
    val nnzResult = result.count()
    val time = (System.nanoTime() - start) / 1e9
    
    println(f"SpMM (CSR×CSC): $time%.4f seconds")
    println(f"Result: $numRows×$numCols with $nnzResult non-zeros")
  }

  def runSpMMSparse(sc: SparkContext, spark: SparkSession): Unit = {
    println("\n>>> Running SpMM Sparse Benchmarks (Section 5.2)")
    
   
    import benchmarks.{SpMMSparseBenchmark, PerformanceBenchmark}
    
 
    val smallResults = SpMMSparseBenchmark.runSpMMSparseBenchmarks(sc, spark, "small")
    SpMMSparseBenchmark.printResults(smallResults)
    SpMMSparseBenchmark.saveResultsToCSV(smallResults, "results/spmm_sparse_small.csv")
    
 
    val largeResults = SpMMSparseBenchmark.runSpMMSparseBenchmarks(sc, spark, "large")
    SpMMSparseBenchmark.printResults(largeResults)
    SpMMSparseBenchmark.saveResultsToCSV(largeResults, "results/spmm_sparse_large.csv")
  }


  def runMTTKRP(sc: SparkContext, spark: SparkSession): Unit = {
    println("\n>>> Running MTTKRP Benchmarks (Tensor Operations)")
    
    import benchmarks.MTTKRPBenchmark
    
 
    val smallResults = MTTKRPBenchmark.runMTTKRPBenchmarks(sc, spark, "small")
    MTTKRPBenchmark.printResults(smallResults)
    MTTKRPBenchmark.saveResultsToCSV(smallResults, "results/mttkrp_small.csv")
    
 
    val largeResults = MTTKRPBenchmark.runMTTKRPBenchmarks(sc, spark, "large")
    MTTKRPBenchmark.printResults(largeResults)
    MTTKRPBenchmark.saveResultsToCSV(largeResults, "results/mttkrp_large.csv")
  }
  
 
  def runWithContext(test: (SparkContext, SparkSession) => Unit): Unit = {
    val conf = new SparkConf()
      .setAppName("PDSS-Benchmarks")
      .setMaster("local[*]")
      .set("spark.executor.memory", "2g")
      .set("spark.driver.memory", "2g")
    
    val sc = new SparkContext(conf)
    val spark = SparkSession.builder().config(conf).getOrCreate()
    sc.setLogLevel("ERROR")
    
    try {
      test(sc, spark)
    } finally {
      spark.stop()
      sc.stop()
    }
  }
  
  def runMicrobenchmarks(sc: SparkContext, spark: SparkSession): Unit = {
    println("\n>>> Running Microbenchmarks (Section 5.2)")
    
   
    new java.io.File("results").mkdirs()
    
  
    val smallResults = PerformanceBenchmark.runSpMVBenchmarks(sc, spark, "small")
    PerformanceBenchmark.printResults(smallResults)
    PerformanceBenchmark.saveResultsToCSV(smallResults, "results/microbench_small.csv")
 
    val largeResults = PerformanceBenchmark.runSpMVBenchmarks(sc, spark, "large")
    PerformanceBenchmark.printResults(largeResults)
    PerformanceBenchmark.saveResultsToCSV(largeResults, "results/microbench_large.csv")
 
    println("\n>>> Running SpMM Benchmarks (Optional)")
    val spmmResults = PerformanceBenchmark.runSpMMBenchmarks(sc, spark, "small")
    PerformanceBenchmark.printResults(spmmResults)
  }
  
  def runScalability(): Unit = {
    println("\n>>> Running Scalability Tests (Section 5.3)")
    println("NOTE: This test creates multiple SparkContexts sequentially")
 
    new java.io.File("results").mkdirs()
    
    val results = ScalabilityTest.testScalability("large")
    ScalabilityTest.printScalabilityResults(results)
    ScalabilityTest.saveResultsToCSV(results, "results/scalability.csv")
  }
  
  def runAblation(sc: SparkContext): Unit = {
    println("\n>>> Running Ablation Study (Section 5.4)")
    
    val results = AblationStudy.runAblationStudy(sc, "large")
    AblationStudy.printAblationResults(results)
  }
  
  def runPageRank(sc: SparkContext): Unit = {
    println("\n>>> Running PageRank Demo (Section 5.5)")
    
    PageRankDemoSimple.runPageRankDemo(sc, numNodes = 100, numIterations = 10)
  }
  
  def runAlgebraic(sc: SparkContext): Unit = {
    println("\n>>> Running Algebraic Optimizations Demo (Section 4.2)")
    
    import common.DataLoaders
    import adv_optimizations.AlgebraicOptimizations
    
 
    val (matrix, numRows, numCols, nnz) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/large/sparse_matrix_large.mtx")
    
    val (vector, vecSize) = 
      DataLoaders.loadDenseVector(sc, "data/raw-format/large/dense_vector_large.txt")
    
 
    AlgebraicOptimizations.demonstrateAlgebraicOptimizations(
      matrix, vector, numRows, numCols, sc
    )
    
  
    println(AlgebraicOptimizations.getOptimizationSummary())
  }
  
  def runAllBenchmarks(): Unit = {
    println("\n>>> Running ALL Benchmarks")
    println("=" * 70)
    
 
    new java.io.File("results").mkdirs()
    
  
    runWithContext(runMicrobenchmarks)

   println("\n" + "=" * 70)
    println("Running SpMM Sparse benchmarks...")
    println("=" * 70)
    
    runWithContext(runSpMMSparse)  
    
    println("\n" + "=" * 70)
    println("Running MTTKRP benchmarks...")
    println("=" * 70)

    println("\n" + "=" * 70)
    println("Running raw baseline benchmarks...")
    println("=" * 70)
    
    runWithContext(runRawBaseline)
    
    println("\n" + "=" * 70)
    println("Running SpMM optimized benchmarks...")
    println("=" * 70)
    
    runWithContext(runSpMMOptimized)
    
    runWithContext(runMTTKRP)  // Pass both sc and spark
    
    println("\n" + "=" * 70)
    println("ALL BENCHMARKS COMPLETE (5 OPERATIONS)!")
    println("=" * 70)
    println("\nResults saved to: results/")
    println("  - microbench_small.csv")
    println("  - microbench_large.csv")
    println("  - spmm_sparse_small.csv")
    println("  - spmm_sparse_large.csv")
    println("  - mttkrp_small.csv")
    println("  - mttkrp_large.csv")
    println("  - scalability.csv")
    
    println("\n" + "=" * 70)
    println("ALL BENCHMARKS COMPLETE (INCLUDING SPMM SPARSE & MTTKRP)!")
    println("=" * 70)
    
    println("\n" + "=" * 70)
    println("Microbenchmarks complete. Starting scalability tests...")
    println("=" * 70)
    
    runScalability()
    
    println("\n" + "=" * 70)
    println("Scalability tests complete. Starting ablation study...")
    println("=" * 70)
    
 
    runWithContext((sc, spark) => runAblation(sc))
    
    println("\n" + "=" * 70)
    println("Ablation study complete. Starting PageRank demo...")
    println("=" * 70)
    
 
    runWithContext((sc, spark) => runPageRank(sc))
    
    println("\n" + "=" * 70)
    println("PageRank demo complete. Starting algebraic optimizations...")
    println("=" * 70)
    
   
    runWithContext((sc, spark) => runAlgebraic(sc))
    
    println("\n" + "=" * 70)
    println("ALL BENCHMARKS COMPLETE!")
    println("=" * 70)
    println("\nResults saved to: results/")
    println("  - microbench_small.csv")
    println("  - microbench_large.csv")
    println("  - scalability.csv")
  }
  
  def printUsage(): Unit = {
    println("""
      |Usage: sbt "runMain BenchmarkRunner [test-suite]"
      |
      |Test suites:
      |  microbench  - Run microbenchmarks (5.2)
      |  scalability - Test scalability with cores (5.3)
      |  ablation    - Run ablation study (5.4)
      |  pagerank    - Run PageRank demo (5.5)
      |  algebraic   - Run algebraic optimizations (4.2)
      |  spmmsparse  - Run SpMM Sparse benchmarks
      |  mttkrp      - Run MTTKRP benchmarks
      |  raw         - Run raw baseline (no optimizations)
      |  spmmopt     - Run SpMM optimized (CSR/CSC)
      |  all         - Run all tests (default)
      """.stripMargin)
  }
  def generateSparseMatrix(
    sc: SparkContext,
    rows: Int,
    cols: Int,
    density: Double,
    seed: Long
  ): org.apache.spark.rdd.RDD[common.COOEntry] = {
    import common.COOEntry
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