package small

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import tensor.{TensorFormats, MTTKRP, TensorCOO, FactorMatrix}
import operations.RawBaseline

object MTTKRPSmall {
  
  def main(args: Array[String]): Unit = {
    val conf = new SparkConf().setAppName("MTTKRP-Small").setMaster("local[*]")
    val sc = new SparkContext(conf)
    val spark = SparkSession.builder().config(conf).getOrCreate()
    sc.setLogLevel("ERROR")
    
    try {
      println("=" * 70)
      println("MTTKRP - SMALL TENSOR (100×100×20, 70% sparsity)")
      println("=" * 70)
      
      // Generate 20×20×20 tensor with 75% sparsity (25% density)
      val dims = (100, 100, 100)
      val rank = 5
      val density = 0.3
      
      val tensorData = TensorFormats.generateRandomSparseTensor(dims, density, seed = 42)
      val tensor = sc.parallelize(tensorData)
      
      var factorA = TensorFormats.generateRandomFactorMatrix(dims._1, rank, seed = 1)
      var factorB = TensorFormats.generateRandomFactorMatrix(dims._2, rank, seed = 2)
      var factorC = TensorFormats.generateRandomFactorMatrix(dims._3, rank, seed = 3)
      
      println(f"Tensor: ${dims._1}×${dims._2}×${dims._3}, ${tensorData.length} non-zeros")
      println(f"Actual sparsity: ${(1 - tensorData.length.toDouble / (dims._1 * dims._2 * dims._3)) * 100}%.2f%%")
      println(f"Rank: $rank")
      println()
      
      println("=" * 70)
      println("SINGLE MTTKRP OPERATION (Mode-0)")
      println("=" * 70)
      
      // 1. Raw Baseline
      println("\n1. Raw Baseline (no broadcast, no optimization)...")
      val t1 = System.nanoTime()
      val r1 = RawBaseline.rawMTTKRP(tensor, factorB, factorC, sc)
      val time1 = (System.nanoTime() - t1) / 1e9
      println(f"   Time: $time1%.4f seconds")
      println(f"   Result: ${dims._1}×${rank} factor matrix")
      
      // 2. COO (Distributed RDD)
      println("\n2. COO (Distributed RDD with broadcast)...")
      val t2 = System.nanoTime()
      val r2 = MTTKRP.computeMode0(tensor, factorB, factorC, sc)
      val time2 = (System.nanoTime() - t2) / 1e9
      println(f"   Time: $time2%.4f seconds")
      println(f"   Speedup vs Raw: ${time1/time2}%.2f×")
      
      // 3. CSF (Local with conversion)
      println("\n3. CSF (Local with cache optimization)...")
      val convStart = System.nanoTime()
      val tensorCSF = TensorFormats.cooToCSF(tensorData, dims)
      val convTime = (System.nanoTime() - convStart) / 1e9
      println(f"   Conversion time: $convTime%.4f seconds")
      
      val t3 = System.nanoTime()
      // Manual CSF MTTKRP computation
      val resultDataCSF = Array.fill(dims._1, rank)(0.0)
      
      var sliceIdx = 0
      while (sliceIdx < dims._1) {
        val fiberStart = tensorCSF.mode0Ptr(sliceIdx)
        val fiberEnd = tensorCSF.mode0Ptr(sliceIdx + 1)
        
        var fiberIdx = fiberStart
        while (fiberIdx < fiberEnd) {
          val j = tensorCSF.mode1Idx(fiberIdx)
          val elemStart = tensorCSF.mode1Ptr(fiberIdx)
          val elemEnd = tensorCSF.mode1Ptr(fiberIdx + 1)
          
          var elemIdx = elemStart
          while (elemIdx < elemEnd) {
            val k = tensorCSF.mode2Idx(elemIdx)
            val value = tensorCSF.values(elemIdx)
            
            var r = 0
            while (r < rank) {
              resultDataCSF(sliceIdx)(r) += value * factorB.data(j)(r) * factorC.data(k)(r)
              r += 1
            }
            elemIdx += 1
          }
          fiberIdx += 1
        }
        sliceIdx += 1
      }
      
      val time3 = (System.nanoTime() - t3) / 1e9
      println(f"   Execution time: $time3%.4f seconds")
      println(f"   Total time (with conversion): ${time3 + convTime}%.4f seconds")
      println(f"   Speedup vs Raw (execution only): ${time1/time3}%.2f×")
      println(f"   Speedup vs Raw (with conversion): ${time1/(time3+convTime)}%.2f×")
      
      // 4. Spark DataFrame
      println("\n4. Spark DataFrame...")
      import spark.implicits._
      val dfTensor = tensor.map(e => (e.i, e.j, e.k, e.value)).toDF("i", "j", "k", "value")
      
      val t4 = System.nanoTime()
      val resultDF = dfTensor.rdd.map { row =>
        val i = row.getInt(0)
        val j = row.getInt(1)
        val k = row.getInt(2)
        val value = row.getDouble(3)
        
        (0 until rank).map { r =>
          ((i, r), value * factorB.data(j)(r) * factorC.data(k)(r))
        }
      }.flatMap(identity)
        .reduceByKey(_ + _)
        .count()
      
      val time4 = (System.nanoTime() - t4) / 1e9
      println(f"   Time: $time4%.4f seconds")
      println(f"   Speedup vs Raw: ${time1/time4}%.2f×")
      
      println()
      println("=" * 70)
      println("SINGLE MTTKRP SUMMARY")
      println("=" * 70)
      println(f"1. Raw Baseline:        $time1%.4f s  (1.00×)")
      println(f"2. COO (Distributed):   $time2%.4f s  (${time1/time2}%.2f×)")
      println(f"3. CSF (exec only):     $time3%.4f s  (${time1/time3}%.2f×)")
      println(f"   CSF (with conv):     ${time3+convTime}%.4f s  (${time1/(time3+convTime)}%.2f×)")
      println(f"4. Spark DataFrame:     $time4%.4f s  (${time1/time4}%.2f×)")
      println("=" * 70)
      
       
      println()
      println("=" * 70)
      println("CP-ALS COMPLETE ITERATION (3 Modes)")
      println("=" * 70)
      
    
      factorA = TensorFormats.generateRandomFactorMatrix(dims._1, rank, seed = 1)
      factorB = TensorFormats.generateRandomFactorMatrix(dims._2, rank, seed = 2)
      factorC = TensorFormats.generateRandomFactorMatrix(dims._3, rank, seed = 3)
      
       
      println("\n--- COO-based CP-ALS (3 modes) ---")
      val cooCPStart = System.nanoTime()
      
      factorA = MTTKRP.computeMode0(tensor, factorB, factorC, sc)
      val tensorMode1 = sc.parallelize(tensorData.map(e => TensorCOO(e.j, e.i, e.k, e.value)))
      factorB = MTTKRP.computeMode0(tensorMode1, factorA, factorC, sc)
      val tensorMode2 = sc.parallelize(tensorData.map(e => TensorCOO(e.k, e.i, e.j, e.value)))
      factorC = MTTKRP.computeMode0(tensorMode2, factorA, factorB, sc)
      
      val cooCPTime = (System.nanoTime() - cooCPStart) / 1e9
      
 
      val cooError = computeError(tensorData, factorA, factorB, factorC)
      
      println(f"   Total time: $cooCPTime%.4f seconds")
      println(f"   Reconstruction error: ${cooError * 100}%.2f%%")
      
      // CSF-based CP-ALS
      println("\n--- CSF-based CP-ALS (3 modes) ---")
      
      // Reset factors
      factorA = TensorFormats.generateRandomFactorMatrix(dims._1, rank, seed = 1)
      factorB = TensorFormats.generateRandomFactorMatrix(dims._2, rank, seed = 2)
      factorC = TensorFormats.generateRandomFactorMatrix(dims._3, rank, seed = 3)
      
      // Convert tensors for all modes
      val tensorCSF0 = TensorFormats.cooToCSF(tensorData, dims)
      val tensorCSF1 = TensorFormats.cooToCSF(
        tensorData.map(e => TensorCOO(e.j, e.i, e.k, e.value)), 
        (dims._2, dims._1, dims._3)
      )
      val tensorCSF2 = TensorFormats.cooToCSF(
        tensorData.map(e => TensorCOO(e.k, e.i, e.j, e.value)), 
        (dims._3, dims._1, dims._2)
      )
      
      val csfCPStart = System.nanoTime()
      
      // Mode-0
      factorA = computeCSFMode(tensorCSF0, factorB, factorC, dims._1, rank)
      // Mode-1
      factorB = computeCSFMode(tensorCSF1, factorA, factorC, dims._2, rank)
      // Mode-2
      factorC = computeCSFMode(tensorCSF2, factorA, factorB, dims._3, rank)
      
      val csfCPTime = (System.nanoTime() - csfCPStart) / 1e9
      
      // Compute reconstruction error
      val csfError = computeError(tensorData, factorA, factorB, factorC)
      
      println(f"   Total time: $csfCPTime%.4f seconds")
      println(f"   Reconstruction error: ${csfError * 100}%.2f%%")
      
      println()
      println("=" * 70)
      println("CP-ALS ITERATION SPEEDUP ANALYSIS")
      println("=" * 70)
      println(f"COO CP-ALS (3 modes):     $cooCPTime%.4f s")
      println(f"CSF CP-ALS (3 modes):     $csfCPTime%.4f s")
      println(f"CSF Speedup:              ${cooCPTime/csfCPTime}%.2f× faster")
      println(f"Speedup vs Raw single:    ${time1/csfCPTime}%.2f× (CSF complete vs Raw single)")
      println(f"Speedup vs Raw single:    ${time1/cooCPTime}%.2f× (COO complete vs Raw single)")
      println("=" * 70)
      
      println()
      println("=" * 70)
      println("FINAL SUMMARY")
      println("=" * 70)
      println("Single MTTKRP Operation:")
      println(f"  Raw Baseline:          $time1%.4f s")
      println(f"  COO (Distributed):     $time2%.4f s  (${time1/time2}%.2f× vs Raw)")
      println(f"  CSF (Local):           $time3%.4f s  (${time1/time3}%.2f× vs Raw)")
      println(f"  Spark DataFrame:       $time4%.4f s  (${time1/time4}%.2f× vs Raw)")
      println()
      println("Complete CP-ALS Iteration (3 modes):")
      println(f"  COO-based:             $cooCPTime%.4f s")
      println(f"  CSF-based:             $csfCPTime%.4f s")
      println(f"  CSF vs COO Speedup:    ${cooCPTime/csfCPTime}%.2f×")
      println("=" * 70)
      
    } finally {
      spark.stop()
      sc.stop()
    }
  }
  
  // Helper: Compute CSF-based MTTKRP for one mode
  def computeCSFMode(
    tensorCSF: tensor.CSFTensor,
    factorB: FactorMatrix,
    factorC: FactorMatrix,
    dim0: Int,
    rank: Int
  ): FactorMatrix = {
    val resultData = Array.fill(dim0, rank)(0.0)
    
    var sliceIdx = 0
    while (sliceIdx < dim0) {
      val fiberStart = tensorCSF.mode0Ptr(sliceIdx)
      val fiberEnd = tensorCSF.mode0Ptr(sliceIdx + 1)
      
      var fiberIdx = fiberStart
      while (fiberIdx < fiberEnd) {
        val j = tensorCSF.mode1Idx(fiberIdx)
        val elemStart = tensorCSF.mode1Ptr(fiberIdx)
        val elemEnd = tensorCSF.mode1Ptr(fiberIdx + 1)
        
        var elemIdx = elemStart
        while (elemIdx < elemEnd) {
          val k = tensorCSF.mode2Idx(elemIdx)
          val value = tensorCSF.values(elemIdx)
          
          var r = 0
          while (r < rank) {
            resultData(sliceIdx)(r) += value * factorB.data(j)(r) * factorC.data(k)(r)
            r += 1
          }
          elemIdx += 1
        }
        fiberIdx += 1
      }
      sliceIdx += 1
    }
    
    FactorMatrix(resultData, dim0, rank)
  }
  
  // Helper: Compute reconstruction error
  def computeError(
    tensorData: Array[TensorCOO],
    factorA: FactorMatrix,
    factorB: FactorMatrix,
    factorC: FactorMatrix
  ): Double = {
    var sumSquaredError = 0.0
    var sumSquaredActual = 0.0
    
    tensorData.foreach { entry =>
      val predicted = (0 until factorA.rank).map { r =>
        factorA.data(entry.i)(r) * factorB.data(entry.j)(r) * factorC.data(entry.k)(r)
      }.sum
      
      val error = entry.value - predicted
      sumSquaredError += error * error
      sumSquaredActual += entry.value * entry.value
    }
    
    math.sqrt(sumSquaredError) / math.sqrt(sumSquaredActual)
  }
}