package benchmarks

import org.apache.spark.SparkContext
import org.apache.spark.sql.SparkSession
import org.apache.spark.rdd.RDD
import tensor.{TensorCOO, TensorFormats, FactorMatrix, MTTKRP}

object MTTKRPBenchmark {
  
  case class BenchmarkResult(
    implementation: String,
    operation: String,
    timeSeconds: Double,
    status: String = "✓"
  )
  
  def runMTTKRPBenchmarks(
    sc: SparkContext,
    spark: SparkSession,
    datasetSize: String
  ): Seq[BenchmarkResult] = {
    
    println(s"\n${"=" * 70}")
    println(s"MTTKRP BENCHMARKS - $datasetSize Dataset")
    println("=" * 70)
    
    val (dims, rank, density) = datasetSize match {
      case "small" => ((10, 10, 10), 3, 0.30)
      case "large" => ((100, 100, 100), 5, 0.3)
      case _ => ((50, 50, 50), 4, 0.05)
    }
    
    println(f"Tensor dimensions: ${dims._1}×${dims._2}×${dims._3}")
    println(f"Rank: $rank")
    println(f"Density: ${density * 100}%.2f%% (Sparsity: ${(1 - density) * 100}%.2f%%)")
    
    // Generate sparse tensor
    val tensorData = TensorFormats.generateRandomSparseTensor(dims, density)
    val tensor = sc.parallelize(tensorData)
    val nnz = tensorData.length
    
    println(f"Generated tensor with $nnz non-zeros")
    println(f"Total elements: ${dims._1 * dims._2 * dims._3}")
    println(f"Actual sparsity: ${(1 - nnz.toDouble / (dims._1 * dims._2 * dims._3)) * 100}%.2f%%")
    
    // Convert to CSF format
    println("\nConverting to CSF format...")
    val csfConversionStart = System.nanoTime()  // FIXED: renamed variable
    val csf = TensorFormats.cooToCSF(tensorData, dims)
    val csfConversionTime = (System.nanoTime() - csfConversionStart) / 1e9
    println(f"CSF conversion time: $csfConversionTime%.4f seconds")
    
    // Generate factor matrices
    val factorA = TensorFormats.generateRandomFactorMatrix(dims._1, rank, seed = 1)
    val factorB = TensorFormats.generateRandomFactorMatrix(dims._2, rank, seed = 2)
    val factorC = TensorFormats.generateRandomFactorMatrix(dims._3, rank, seed = 3)
    
    println(f"\nFactor matrices: A(${dims._1}×$rank), B(${dims._2}×$rank), C(${dims._3}×$rank)")
    
    val results = scala.collection.mutable.ArrayBuffer[BenchmarkResult]()
    
    // Warm up
    println("\nWarming up JVM...")
    MTTKRP.computeMode0(tensor, factorB, factorC, sc)
    MTTKRP.computeMode0CSF(csf, factorB, factorC)
    
    // ============ BENCHMARK 1: COO Distributed ============
    println("\n--- Benchmark 1: COO Format (Distributed RDD) ---")
    val cooDistStart = System.nanoTime()
    val resultCOODist = MTTKRP.computeMode0(tensor, factorB, factorC, sc)
    val cooDistTime = (System.nanoTime() - cooDistStart) / 1e9
    println(f"Execution time: $cooDistTime%.4f seconds")
    println(f"Result: ${resultCOODist.numRows}×${resultCOODist.rank} factor matrix")
    results += BenchmarkResult("COO (Distributed)", "MTTKRP", cooDistTime)
    
    // ============ BENCHMARK 2: COO Local ============
    if (nnz < 100000) {
      println("\n--- Benchmark 2: COO Format (Local Sequential) ---")
      val cooLocalStart = System.nanoTime()
      val resultCOOLocal = MTTKRP.computeMode0Local(tensorData, factorB, factorC, dims._1)
      val cooLocalTime = (System.nanoTime() - cooLocalStart) / 1e9
      println(f"Execution time: $cooLocalTime%.4f seconds")
      println(f"Result: ${resultCOOLocal.numRows}×${resultCOOLocal.rank} factor matrix")
      results += BenchmarkResult("COO (Local)", "MTTKRP", cooLocalTime)
    }
    
    // ============ BENCHMARK 3: CSF Local ============
    println("\n--- Benchmark 3: CSF Format (Local) ---")
    val csfBenchStart = System.nanoTime()  // FIXED: renamed variable
    val resultCSF = MTTKRP.computeMode0CSF(csf, factorB, factorC)
    val csfTime = (System.nanoTime() - csfBenchStart) / 1e9
    println(f"Execution time: $csfTime%.4f seconds")
    println(f"Result: ${resultCSF.numRows}×${resultCSF.rank} factor matrix")
    results += BenchmarkResult("CSF (Local)", "MTTKRP", csfTime)
    
    // ============ BENCHMARK 4: DataFrame ============
    println("\n--- Benchmark 4: Spark DataFrame ---")
    val dfStart = System.nanoTime()
    val dfResult = dataframeMTTKRP(spark, tensor, factorB, factorC, sc)
    val dfTime = (System.nanoTime() - dfStart) / 1e9
    println(f"Execution time: $dfTime%.4f seconds")
    results += BenchmarkResult("Spark DataFrame", "MTTKRP", dfTime)
    
    // ============ COMPARISON: COO vs CSF ============
    println("\n" + "=" * 70)
    println("COO vs CSF COMPARISON")
    println("=" * 70)
    
    if (nnz < 100000) {
      val cooLocal = results.find(_.implementation == "COO (Local)").get
      val csfLocal = results.find(_.implementation == "CSF (Local)").get
      
      val speedup = cooLocal.timeSeconds / csfLocal.timeSeconds
      
      println(f"COO (Local):     ${cooLocal.timeSeconds}%.4f seconds")
      println(f"CSF (Local):     ${csfLocal.timeSeconds}%.4f seconds")
      println(f"CSF Speedup:     ${speedup}%.2fx")
      
      if (speedup > 1.0) {
        println(f"✓ CSF is ${speedup}%.2fx faster due to better cache locality")
      } else {
        println(f"⚠ COO is ${1/speedup}%.2fx faster (small tensor - conversion overhead)")
      }
    }
    
    // ============ COMPLETE CP-ALS ITERATION ============
    println("\n" + "=" * 70)
    println("COMPLETE CP-ALS ITERATION - COO vs CSF")
    println("=" * 70)
    
    // COO-based CP-ALS
    println("\n--- COO-based CP-ALS (3 modes) ---")
    val cooALSStart = System.nanoTime()
    val newA_COO = MTTKRP.computeMode0(tensor, factorB, factorC, sc)
    val newB_COO = MTTKRP.computeMode1(tensor, newA_COO, factorC, sc)
    val newC_COO = MTTKRP.computeMode2(tensor, newA_COO, newB_COO, sc)
    val cooALSTime = (System.nanoTime() - cooALSStart) / 1e9
    val cooError = MTTKRP.computeError(tensor, newA_COO, newB_COO, newC_COO, sc)
    println(f"Total time: $cooALSTime%.4f seconds")
    println(f"Reconstruction error: ${cooError * 100}%.4f%%")
    
    // CSF-based CP-ALS
    println("\n--- CSF-based CP-ALS (3 modes) ---")
    val csfALSStart = System.nanoTime()
    val newA_CSF = MTTKRP.computeMode0CSF(csf, factorB, factorC)
    val newB_CSF = MTTKRP.computeMode1CSF(csf, newA_CSF, factorC)
    val newC_CSF = MTTKRP.computeMode2CSF(csf, newA_CSF, newB_CSF)
    val csfALSTime = (System.nanoTime() - csfALSStart) / 1e9
    val csfError = MTTKRP.computeErrorCSF(csf, newA_CSF, newB_CSF, newC_CSF)
    println(f"Total time: $csfALSTime%.4f seconds")
    println(f"Reconstruction error: ${csfError * 100}%.4f%%")
    
    val alsSpeedup = cooALSTime / csfALSTime
    println(f"\n--- CP-ALS Speedup ---")
    println(f"COO: $cooALSTime%.4f seconds")
    println(f"CSF: $csfALSTime%.4f seconds")
    println(f"CSF Speedup: ${alsSpeedup}%.2fx for complete iteration")
    
    results.toSeq
  }
  
  def dataframeMTTKRP(
    spark: SparkSession,
    tensor: RDD[TensorCOO],
    factorB: FactorMatrix,
    factorC: FactorMatrix,
    sc: SparkContext
  ): FactorMatrix = {
    
    import spark.implicits._
    
    val rank = factorB.rank
    val bFactorB = sc.broadcast(factorB)
    val bFactorC = sc.broadcast(factorC)
    
    val tensorDF = tensor.map(e => (e.i, e.j, e.k, e.value))
      .toDF("i", "j", "k", "value")
    
    val contributions = tensorDF.rdd.flatMap { row =>
      val i = row.getInt(0)
      val j = row.getInt(1)
      val k = row.getInt(2)
      val tensorVal = row.getDouble(3)
      
      (0 until rank).map { r =>
        val contrib = tensorVal * 
                     bFactorB.value.data(j)(r) * 
                     bFactorC.value.data(k)(r)
        ((i, r), contrib)
      }
    }
    
    val aggregated = contributions.reduceByKey(_ + _)
    
    val resultData = Array.fill(factorB.numRows, rank)(0.0)
    aggregated.collect().foreach { case ((i, r), value) =>
      resultData(i)(r) = value
    }
    
    FactorMatrix(resultData, factorB.numRows, rank)
  }
  
  def printResults(results: Seq[BenchmarkResult]): Unit = {
    println("\n" + "=" * 70)
    println("BENCHMARK RESULTS SUMMARY")
    println("=" * 70)
    
    println(f"${"Implementation"}%-25s ${"Operation"}%-15s ${"Time (s)"}%-12s ${"Status"}%-6s")
    println("-" * 70)
    
    results.foreach { r =>
      println(f"${r.implementation}%-25s ${r.operation}%-15s ${r.timeSeconds}%12.4f ${r.status}%6s")
    }
    
    if (results.nonEmpty) {
      val baselineTime = results.head.timeSeconds
      
      println("\nSpeedup vs COO (Distributed):")
      println("-" * 50)
      
      results.foreach { r =>
        val speedup = baselineTime / r.timeSeconds
        println(f"${r.implementation}%-25s: ${speedup}%.2fx")
      }
    }
  }
  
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
    println(f"\nResults saved to: $filename")
  }
}