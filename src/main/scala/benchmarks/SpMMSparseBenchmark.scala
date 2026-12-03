package benchmarks

import org.apache.spark.SparkContext
import org.apache.spark.sql.SparkSession
import org.apache.spark.rdd.RDD
import common.{COOEntry, DataLoaders}
import operations.SpMMSparse
import org.apache.spark.sql.functions._

/**
 * Standardized benchmark for SpMM Sparse
 * Same conditions as SpMV benchmarks for fair comparison
 */
object SpMMSparseBenchmark {
  
  case class BenchmarkResult(
    implementation: String,
    operation: String,
    timeSeconds: Double,
    status: String = "✓"
  )
  
  /**
   * Run SpMM Sparse benchmarks on standard datasets
   */
  def runSpMMSparseBenchmarks(
    sc: SparkContext,
    spark: SparkSession,
    datasetSize: String
  ): Seq[BenchmarkResult] = {
    
    println(s"\n${"=" * 70}")
    println(s"SpMM SPARSE BENCHMARKS - $datasetSize Dataset")
    println("=" * 70)
    
    // Load sparse matrices A and B
    val (matrixA, numRows, numCols, nnzA) = 
      DataLoaders.loadSparseMatrixCOO(sc, s"data/raw-format/$datasetSize/sparse_matrix_$datasetSize.mtx")
    
    val (matrixB, _, _, nnzB) = 
      DataLoaders.loadSparseMatrixCOO(sc, s"data/raw-format/$datasetSize/sparse_matrix_$datasetSize.mtx")
    
    println(f"Loaded Matrix A: $numRows x $numCols with $nnzA non-zeros")
    println(f"Loaded Matrix B: $numCols x $numCols with $nnzB non-zeros")
    println(f"Matrix A: $numRows x $numCols, NNZ: $nnzA, Sparsity: ${(1 - nnzA.toDouble / (numRows * numCols)) * 100}%.2f%%")
    println(f"Matrix B: $numCols x $numCols, NNZ: $nnzB, Sparsity: ${(1 - nnzB.toDouble / (numCols * numCols)) * 100}%.2f%%")
    
    val results = scala.collection.mutable.ArrayBuffer[BenchmarkResult]()
    
    // Warm up JVM
    println("\nWarming up JVM...")
    SpMMSparse.multiply(matrixA, matrixB, numRows, numCols, numCols).count()
    
    // Benchmark 1: Your RDD (COO) - Basic
    println("\nExecuting: Your RDD (COO) - SpMM Sparse")
    val cooStart = System.nanoTime()
    val cooResult = SpMMSparse.multiply(matrixA, matrixB, numRows, numCols, numCols)
    val cooNnz = cooResult.count()
    val cooTime = (System.nanoTime() - cooStart) / 1e9
    println(f"Completed in $cooTime%.4f seconds")
    println(f"Result: $numRows x $numCols with $cooNnz non-zeros")
    results += BenchmarkResult("Your RDD (COO)", "SpMM-Sparse", cooTime)
    
    // Benchmark 2: Your RDD (COO) - Optimized with co-partitioning
    println("\nExecuting: Your RDD (COO-Optimized) - SpMM Sparse")
    val cooOptStart = System.nanoTime()
    val cooOptResult = SpMMSparse.multiplyOptimized(matrixA, matrixB, numRows, numCols, numCols, 8)
    val cooOptNnz = cooOptResult.count()
    val cooOptTime = (System.nanoTime() - cooOptStart) / 1e9
    println(f"Completed in $cooOptTime%.4f seconds")
    println(f"Result: $numRows x $numCols with $cooOptNnz non-zeros")
    results += BenchmarkResult("Your RDD (COO-Opt)", "SpMM-Sparse", cooOptTime)
    
    // Benchmark 3: Spark DataFrame
    println("\nExecuting: Spark DataFrame - SpMM Sparse")
    val dfStart = System.nanoTime()
    val dfResult = dataframeSpMMSparse(spark, matrixA, matrixB, numRows, numCols)
    val dfTime = (System.nanoTime() - dfStart) / 1e9
    println(f"Completed in $dfTime%.4f seconds")
    results += BenchmarkResult("Spark DataFrame", "SpMM-Sparse", dfTime)
    
    // Benchmark 4: MLlib (if available)
    // Note: MLlib doesn't have direct Sparse×Sparse, so we skip or approximate
    println("\nMLlib IndexedRowMatrix: Not directly supported for Sparse×Sparse")
    println("(MLlib primarily supports Dense operations)")
    
    results.toSeq
  }
  
  /**
   * DataFrame-based SpMM Sparse implementation
   */
  def dataframeSpMMSparse(
    spark: SparkSession,
    matrixA: RDD[COOEntry],
    matrixB: RDD[COOEntry],
    numRows: Int,
    numCols: Int
    ): Long = {
    
    import spark.implicits._
    import org.apache.spark.sql.functions.{abs, sum}  // ADD THIS IMPORT
    
    // Convert to DataFrames
    val dfA = matrixA.map(e => (e.row, e.col, e.value)).toDF("row", "col_a", "value_a")
    val dfB = matrixB.map(e => (e.row, e.col, e.value)).toDF("row_b", "col", "value_b")
    
    // Join on A.col = B.row
    val joined = dfA.join(dfB, dfA("col_a") === dfB("row_b"))
    
    // Compute partial products
    val products = joined
        .select($"row", $"col", ($"value_a" * $"value_b").alias("partial"))
        .groupBy("row", "col")
        .agg(sum("partial").alias("total"))  // Use agg with sum function
        .filter(abs($"total") > 1e-10)        // Now abs works correctly
    
    products.count()
}
  
  /**
   * Print benchmark results in standardized format
   */
  def printResults(results: Seq[BenchmarkResult]): Unit = {
    println("\n" + "=" * 70)
    println("BENCHMARK RESULTS SUMMARY")
    println("=" * 70)
    
    println(f"${"Implementation"}%-25s ${"Operation"}%-15s ${"Time (s)"}%-12s ${"Status"}%-6s")
    println("-" * 70)
    
    results.foreach { r =>
      println(f"${r.implementation}%-25s ${r.operation}%-15s ${r.timeSeconds}%12.4f ${r.status}%6s")
    }
    
    // Calculate speedups
    if (results.nonEmpty) {
      val baselineTime = results.head.timeSeconds
      
      println("\nSpeedup vs Your RDD (COO):")
      println("-" * 50)
      
      results.foreach { r =>
        val speedup = baselineTime / r.timeSeconds
        println(f"${r.implementation}%-25s: ${speedup}%.2fx")
      }
    }
  }
  
  /**
   * Save results to CSV
   */
  def saveResultsToCSV(results: Seq[BenchmarkResult], filename: String): Unit = {
    import java.io.PrintWriter
    import java.io.File
    
    new File("results").mkdirs()
    
    val writer = new PrintWriter(new File(filename))
    writer.println("Implementation,Operation,TimeSeconds,Status")
    
    results.foreach { r =>
      writer.println(s"${r.implementation},${r.operation},${r.timeSeconds},${r.status}")
    }
    
    writer.close()
    println(f"Results saved to: $filename")
  }
}