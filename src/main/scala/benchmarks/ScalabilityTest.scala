package benchmarks

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.SparkSession
import operations.SpMVDense
import common.DataLoaders

/**
 * Test scalability with varying number of cores
 * Measures: speedup, efficiency, scaling limits
 */
object ScalabilityTest {
  
  case class ScalabilityResult(
    numCores: Int,
    executionTime: Double,
    speedup: Double,
    efficiency: Double
  )
  
  def testScalability(dataSize: String): Seq[ScalabilityResult] = {
    
    println("\n" + "=" * 70)
    println(s"SCALABILITY TEST - $dataSize Dataset")
    println("=" * 70)
    
    val results = scala.collection.mutable.ArrayBuffer[ScalabilityResult]()
    val coreConfigs = Seq(1, 2, 4, 8)
    
    var baselineTime: Option[Double] = None
    
    coreConfigs.foreach { numCores =>
      println(f"\n--- Testing with $numCores cores ---")
      
      // Create new Spark context with specified cores
      val conf = new SparkConf()
        .setAppName(s"ScalabilityTest-$numCores-cores")
        .setMaster(s"local[$numCores]")
        .set("spark.executor.memory", "2g")
        .set("spark.driver.memory", "2g")
        .set("spark.ui.enabled", "false")  // Disable UI to avoid port conflicts
      
      var sc: SparkContext = null
      
      try {
        sc = new SparkContext(conf)
        sc.setLogLevel("ERROR")
        
        // Load data
        val (cooMatrix, numRows, numCols, nnz) = 
          DataLoaders.loadSparseMatrixCOO(sc, s"data/raw-format/$dataSize/sparse_matrix_$dataSize.mtx")
        
        val (denseVector, vecSize) = 
          DataLoaders.loadDenseVector(sc, s"data/raw-format/$dataSize/dense_vector_$dataSize.txt")
        
        // Warm-up
        SpMVDense.multiply(cooMatrix, denseVector, sc).count()
        
        // Benchmark (run 3 times, take average)
        val times = (1 to 3).map { _ =>
          val start = System.nanoTime()
          val result = SpMVDense.multiply(cooMatrix, denseVector, sc)
          result.count()
          (System.nanoTime() - start) / 1e9
        }
        
        val executionTime = times.sum / times.length
        
        println(f"Execution time (avg of 3 runs): $executionTime%.4f seconds")
        
        // Calculate metrics
        if (baselineTime.isEmpty) {
          baselineTime = Some(executionTime)
        }
        
        val speedup = baselineTime.get / executionTime
        val efficiency = speedup / numCores
        
        results += ScalabilityResult(numCores, executionTime, speedup, efficiency)
        
        println(f"Speedup: ${speedup}%.2fx")
        println(f"Efficiency: ${efficiency * 100}%.1f%%")
        
      } catch {
        case e: Exception =>
          println(s"Error testing $numCores cores: ${e.getMessage}")
          e.printStackTrace()
      } finally {
        if (sc != null) {
          sc.stop()
          // Wait for clean shutdown
          Thread.sleep(2000)
        }
      }
    }
    
    results.toSeq
  }
  
  def printScalabilityResults(results: Seq[ScalabilityResult]): Unit = {
    println("\n" + "=" * 70)
    println("SCALABILITY RESULTS")
    println("=" * 70)
    
    println(f"\n${"Cores"}%6s ${"Time (s)"}%12s ${"Speedup"}%10s ${"Efficiency"}%12s")
    println("-" * 70)
    
    results.foreach { r =>
      println(f"${r.numCores}%6d ${r.executionTime}%12.4f ${r.speedup}%10.2fx ${r.efficiency * 100}%11.1f%%")
    }
    
    // Analysis
    println("\n" + "=" * 70)
    println("ANALYSIS")
    println("=" * 70)
    
    if (results.size >= 2) {
      val idealSpeedup = results.last.numCores.toDouble
      val actualSpeedup = results.last.speedup
      val scalingEfficiency = (actualSpeedup / idealSpeedup) * 100
      
      println(f"\nMaximum cores tested: ${results.last.numCores}")
      println(f"Ideal speedup (linear): ${idealSpeedup}%.1fx")
      println(f"Actual speedup: ${actualSpeedup}%.2fx")
      println(f"Scaling efficiency: $scalingEfficiency%.1f%%")
      
      if (scalingEfficiency > 80) {
        println("✓ Excellent scaling - near-linear")
      } else if (scalingEfficiency > 60) {
        println("⚠ Good scaling - some overhead")
      } else {
        println("✗ Poor scaling - significant overhead")
      }
    }
  }
  
  /**
   * Save results to CSV
   */
  def saveResultsToCSV(results: Seq[ScalabilityResult], filename: String): Unit = {
    import java.io.PrintWriter
    import java.io.File
    
    val writer = new PrintWriter(new File(filename))
    
    writer.println("NumCores,ExecutionTime,Speedup,Efficiency")
    results.foreach { r =>
      writer.println(s"${r.numCores},${r.executionTime},${r.speedup},${r.efficiency}")
    }
    
    writer.close()
    println(f"\nScalability results saved to: $filename")
  }
}