package benchmarks

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD
import common.{COOEntry,DataLoaders}
import operations.SpMVDense
import optimizations.{OptimizedOperations, CustomPartitioners}
import adv_data_layouts.{CSRFormat, SpMVCSR}

 
object AblationStudy {
  
  case class AblationResult(
    configuration: String,
    executionTime: Double,
    speedup: Double,
    description: String
  )
  
  def runAblationStudy(
    sc: SparkContext,
    dataSize: String
  ): Seq[AblationResult] = {
    
    println("\n" + "=" * 70)
    println("ABLATION STUDY - Impact of Each Optimization")
    println("=" * 70)
    
    val results = scala.collection.mutable.ArrayBuffer[AblationResult]()
    
    // Load data
    val (cooMatrix, numRows, numCols, nnz) = 
      DataLoaders.loadSparseMatrixCOO(sc, s"data/raw-format/$dataSize/sparse_matrix_$dataSize.mtx")
    
    val (denseVector, vecSize) = 
      DataLoaders.loadDenseVector(sc, s"data/raw-format/$dataSize/dense_vector_$dataSize.txt")
    
    var baselineTime: Double = 0.0
   
    println("\n[1/6] Baseline: COO format, no optimizations")
    val time1 = measureTime {
      val result = SpMVDense.multiply(cooMatrix, denseVector, sc)
      result.count()
    }
    baselineTime = time1
    results += AblationResult(
      "Baseline (COO)",
      time1,
      1.0,
      "Naive implementation with COO format"
    )
    
   
    println("\n[2/6] + Custom Row Partitioner")
    val time2 = measureTime {
      val result = OptimizedOperations.optimizedSpMVDense(
        cooMatrix, denseVector, sc, 
        numPartitions = 4, cacheMatrix = false
      )
      result.count()
    }
    results += AblationResult(
      "+ Custom Partitioner",
      time2,
      baselineTime / time2,
      "Added row-based partitioning"
    )
     
    println("\n[3/6] + Caching")
    val cachedMatrix = cooMatrix.cache()
    cachedMatrix.count() // Materialize cache
    
    val time3 = measureTime {
      // Run 3 iterations to show caching benefit
      for (_ <- 0 until 3) {
        val result = SpMVDense.multiply(cachedMatrix, denseVector, sc)
        result.count()
      }
    }
    val avgTime3 = time3 / 3
    
    cachedMatrix.unpersist()
    
    results += AblationResult(
      "+ Caching",
      avgTime3,
      baselineTime / avgTime3,
      "Added caching for repeated operations"
    )
    
     
    println("\n[4/6] Broadcast already included in baseline")
    results += AblationResult(
      "+ Broadcast",
      time1,
      1.0,
      "Broadcast used in baseline"
    )
    
    println("\n[5/6] + CSR Format")
    val csr = CSRFormat.fromCOO(cooMatrix, numRows, numCols)
    
    val time5 = measureTime {
      SpMVCSR.multiplyLocal(csr, denseVector)
    }
    results += AblationResult(
      "+ CSR Format",
      time5,
      baselineTime / time5,
      "Changed to CSR format for better locality"
    )
     
    println("\n[6/6] All Optimizations Combined")
    val cachedMatrix2 = cooMatrix.cache()
    cachedMatrix2.count()
    
    val time6 = measureTime {
      for (_ <- 0 until 3) {
        val result = OptimizedOperations.optimizedSpMVDense(
          cachedMatrix2, denseVector, sc,
          numPartitions = 4, cacheMatrix = false
        )
        result.count()
      }
    }
    val avgTime6 = time6 / 3
    
    cachedMatrix2.unpersist()
    
    results += AblationResult(
      "All Optimizations",
      avgTime6,
      baselineTime / avgTime6,
      "Partitioning + Caching + Broadcast"
    )
    
    results.toSeq
  }
  
  def measureTime(operation: => Unit): Double = {
    val start = System.nanoTime()
    operation
    (System.nanoTime() - start) / 1e9
  }
  
  def printAblationResults(results: Seq[AblationResult]): Unit = {
    println("\n" + "=" * 70)
    println("ABLATION STUDY RESULTS")
    println("=" * 70)
    
    println(f"\n${"Configuration"}%-30s ${"Time (s)"}%10s ${"Speedup"}%10s")
    println("-" * 70)
    
    results.foreach { r =>
      println(f"${r.configuration}%-30s ${r.executionTime}%10.4f ${r.speedup}%9.2fx")
      println(f"  ${r.description}")
    }
    
    // Incremental impact
    println("\n" + "=" * 70)
    println("INCREMENTAL IMPACT")
    println("=" * 70)
    
    for (i <- 1 until results.size) {
      val prev = results(i - 1)
      val curr = results(i)
      val incrementalSpeedup = prev.executionTime / curr.executionTime
      println(f"${curr.configuration}: ${incrementalSpeedup}%.2fx improvement over previous")
    }
  }
}