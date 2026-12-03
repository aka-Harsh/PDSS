package benchmarks

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.SparkSession
import org.apache.spark.rdd.RDD
import common.{COOEntry, DataLoaders}
import operations._
import adv_data_layouts._
import java.io.PrintWriter
import java.io.File

/**
 * Comprehensive performance benchmarks comparing:
 * 1. Your RDD (COO)
 * 2. Your RDD (CSR)
 * 3. Spark DataFrame
 * 4. MLlib
 */
object PerformanceBenchmark {
  
  case class BenchmarkResult(
    implementation: String,
    operation: String,
    matrixSize: String,
    sparsity: Double,
    executionTime: Double,
    success: Boolean,
    notes: String = ""
  )
  
  def runSpMVBenchmarks(
    sc: SparkContext,
    spark: SparkSession,
    dataSize: String
  ): Seq[BenchmarkResult] = {
    
    println("\n" + "=" * 70)
    println(s"SpMV BENCHMARKS - $dataSize Dataset")
    println("=" * 70)
    
    val results = scala.collection.mutable.ArrayBuffer[BenchmarkResult]()
    
    // Load data
    val (cooMatrix, numRows, numCols, nnz) = 
      DataLoaders.loadSparseMatrixCOO(sc, s"data/raw-format/$dataSize/sparse_matrix_$dataSize.mtx")
    
    val (denseVector, vecSize) = 
      DataLoaders.loadDenseVector(sc, s"data/raw-format/$dataSize/dense_vector_$dataSize.txt")
    
    val sparsity = nnz.toDouble / (numRows * numCols)
    
    println(f"Matrix: $numRows x $numCols, NNZ: $nnz, Sparsity: ${sparsity * 100}%.2f%%")
    
    // Warm-up
    println("\nWarming up JVM...")
    SpMVDense.multiply(cooMatrix, denseVector, sc).count()
    
    // ================================================================
    // Benchmark 1: Your RDD (COO)
    // ================================================================
    try {
      val (result1, time1) = DataFrameBaseline.timeOperation("Your RDD (COO)") {
        val res = SpMVDense.multiply(cooMatrix, denseVector, sc)
        res.count()
        res
      }
      
      results += BenchmarkResult(
        "Your RDD (COO)", "SpMV", s"${numRows}x${numCols}", sparsity, time1, true
      )
    } catch {
      case e: Exception =>
        results += BenchmarkResult(
          "Your RDD (COO)", "SpMV", s"${numRows}x${numCols}", sparsity, 0.0, false, e.getMessage
        )
    }
    
    // ================================================================
    // Benchmark 2: Your RDD (CSR)
    // ================================================================
    try {
      val csr = CSRFormat.fromCOO(cooMatrix, numRows, numCols)
      
      val (result2, time2) = DataFrameBaseline.timeOperation("Your RDD (CSR)") {
        SpMVCSR.multiplyLocal(csr, denseVector)
      }
      
      results += BenchmarkResult(
        "Your RDD (CSR)", "SpMV", s"${numRows}x${numCols}", sparsity, time2, true
      )
    } catch {
      case e: Exception =>
        results += BenchmarkResult(
          "Your RDD (CSR)", "SpMV", s"${numRows}x${numCols}", sparsity, 0.0, false, e.getMessage
        )
    }
    
    // ================================================================
    // Benchmark 3: Spark DataFrame
    // ================================================================
    try {
      val (result3, time3) = DataFrameBaseline.timeOperation("Spark DataFrame") {
        DataFrameBaseline.spMVDense(cooMatrix, denseVector, spark)
      }
      
      results += BenchmarkResult(
        "Spark DataFrame", "SpMV", s"${numRows}x${numCols}", sparsity, time3, true
      )
    } catch {
      case e: Exception =>
        results += BenchmarkResult(
          "Spark DataFrame", "SpMV", s"${numRows}x${numCols}", sparsity, 0.0, false, e.getMessage
        )
    }
    
    // ================================================================
    // Benchmark 4: MLlib
    // ================================================================
    try {
      val mlMatrix = MLlibBaseline.toMLlibIndexedRowMatrix(cooMatrix, numRows, numCols)
      
      val (result4, time4) = MLlibBaseline.timeOperation("MLlib") {
        MLlibBaseline.spMVDense(mlMatrix, denseVector)
      }
      
      results += BenchmarkResult(
        "MLlib IndexedRowMatrix", "SpMV", s"${numRows}x${numCols}", sparsity, time4, true
      )
    } catch {
      case e: Exception =>
        results += BenchmarkResult(
          "MLlib IndexedRowMatrix", "SpMV", s"${numRows}x${numCols}", sparsity, 0.0, false, e.getMessage
        )
    }
    
    results.toSeq
  }
  
  def runSpMMBenchmarks(
    sc: SparkContext,
    spark: SparkSession,
    dataSize: String
  ): Seq[BenchmarkResult] = {
    
    println("\n" + "=" * 70)
    println(s"SpMM BENCHMARKS - $dataSize Dataset")
    println("=" * 70)
    
    val results = scala.collection.mutable.ArrayBuffer[BenchmarkResult]()
    
    // Load data
    val (cooMatrix, numRows, numCols, nnz) = 
      DataLoaders.loadSparseMatrixCOO(sc, s"data/raw-format/$dataSize/sparse_matrix_$dataSize.mtx")
    
    val (denseMatrix, denseRows, denseCols) = 
      DataLoaders.loadDenseMatrix(sc, s"data/raw-format/$dataSize/dense_matrix_$dataSize.txt")
    
    val sparsity = nnz.toDouble / (numRows * numCols)
    
    println(f"Sparse: $numRows x $numCols, Dense: $denseRows x $denseCols")
    
    // Warm-up
    println("\nWarming up JVM...")
    SpMMDense.multiply(cooMatrix, denseMatrix, denseCols).count()
    
    // ================================================================
    // Benchmark 1: Your RDD (COO)
    // ================================================================
    try {
      val (result1, time1) = DataFrameBaseline.timeOperation("Your RDD (COO) - SpMM") {
        val res = SpMMDense.multiply(cooMatrix, denseMatrix, denseCols)
        res.count()
        res
      }
      
      results += BenchmarkResult(
        "Your RDD (COO)", "SpMM-Dense", s"${numRows}x${numCols}", sparsity, time1, true
      )
    } catch {
      case e: Exception =>
        results += BenchmarkResult(
          "Your RDD (COO)", "SpMM-Dense", s"${numRows}x${numCols}", sparsity, 0.0, false, e.getMessage
        )
    }
    
    // ================================================================
    // Benchmark 2: Spark DataFrame (optional)
    // ================================================================
    try {
      val (result2, time2) = DataFrameBaseline.timeOperation("Spark DataFrame - SpMM") {
        DataFrameBaseline.spMMDense(cooMatrix, denseMatrix, denseCols, spark)
      }
      
      results += BenchmarkResult(
        "Spark DataFrame", "SpMM-Dense", s"${numRows}x${numCols}", sparsity, time2, true
      )
    } catch {
      case e: Exception =>
        results += BenchmarkResult(
          "Spark DataFrame", "SpMM-Dense", s"${numRows}x${numCols}", sparsity, 0.0, false, e.getMessage
        )
    }
    
    results.toSeq
  }
  
  def printResults(results: Seq[BenchmarkResult]): Unit = {
    println("\n" + "=" * 70)
    println("BENCHMARK RESULTS SUMMARY")
    println("=" * 70)
    
    println(f"\n${"Implementation"}%-25s ${"Operation"}%-15s ${"Time (s)"}%10s ${"Status"}%10s")
    println("-" * 70)
    
    results.foreach { r =>
      val status = if (r.success) "✓" else "✗"
      println(f"${r.implementation}%-25s ${r.operation}%-15s ${r.executionTime}%10.4f $status%10s")
      if (!r.success && r.notes.nonEmpty) {
        println(f"  Error: ${r.notes}")
      }
    }
    
    // Calculate speedups
    val successfulResults = results.filter(_.success)
    if (successfulResults.nonEmpty) {
      val baseline = successfulResults.head
      println(f"\n\nSpeedup vs ${baseline.implementation}:")
      println("-" * 50)
      
      successfulResults.foreach { r =>
        val speedup = baseline.executionTime / r.executionTime
        println(f"${r.implementation}%-25s: ${speedup}%.2fx")
      }
    }
  }
  
  def saveResultsToCSV(results: Seq[BenchmarkResult], filename: String): Unit = {
    val writer = new PrintWriter(new File(filename))
    
    writer.println("Implementation,Operation,MatrixSize,Sparsity,ExecutionTime,Success,Notes")
    results.foreach { r =>
      writer.println(s"${r.implementation},${r.operation},${r.matrixSize},${r.sparsity},${r.executionTime},${r.success},${r.notes}")
    }
    
    writer.close()
    println(f"\nResults saved to: $filename")
  }
}