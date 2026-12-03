import org.apache.spark.{SparkConf, SparkContext}
import tensor.{TensorCOO, TensorFormats, FactorMatrix, MTTKRP}

object MTTKRPDemo {
  
  def main(args: Array[String]): Unit = {
    
    println("=" * 70)
    println("MTTKRP DEMONSTRATION - Tensor Decomposition")
    println("=" * 70)
    
    val conf = new SparkConf()
      .setAppName("MTTKRP-Demo")
      .setMaster("local[*]")
    
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    
    try {
    
      println("\n>>> Test 1: Small Tensor (10×10×10, rank=3)")
      testMTTKRP(sc, dims = (10, 10, 10), rank = 3, density = 0.1, "small")
      
    
      println("\n>>> Test 2: Medium Tensor (50×50×50, rank=5)")
      testMTTKRP(sc, dims = (50, 50, 50), rank = 5, density = 0.05, "medium")
      
 
      println("\n>>> Test 3: CP-ALS Algorithm (3 iterations)")
      testCPALS(sc, dims = (30, 30, 30), rank = 4, density = 0.08, iterations = 3)
      
    } finally {
      sc.stop()
    }
  }
  
  def testMTTKRP(
    sc: SparkContext,
    dims: (Int, Int, Int),
    rank: Int,
    density: Double,
    testName: String
  ): Unit = {
    
    println(s"\nGenerating ${dims._1}×${dims._2}×${dims._3} sparse tensor...")
    println(f"Density: ${density * 100}%.1f%%, Rank: $rank")
    
 
    val tensorData = TensorFormats.generateRandomSparseTensor(dims, density)
    val tensor = sc.parallelize(tensorData)
    val nnz = tensorData.length
    
    println(f"Tensor: ${dims._1}×${dims._2}×${dims._3} with $nnz non-zeros")
    println(f"Sparsity: ${(1 - nnz.toDouble / (dims._1 * dims._2 * dims._3)) * 100}%.4f%%")
    
     
    val factorA = TensorFormats.generateRandomFactorMatrix(dims._1, rank, seed = 1)
    val factorB = TensorFormats.generateRandomFactorMatrix(dims._2, rank, seed = 2)
    val factorC = TensorFormats.generateRandomFactorMatrix(dims._3, rank, seed = 3)
    
    println(s"\nFactor matrices: A(${dims._1}×$rank), B(${dims._2}×$rank), C(${dims._3}×$rank)")
    
 
    println("\nWarming up...")
    MTTKRP.computeMode0(tensor, factorB, factorC, sc)
    
 
    println("\n--- MTTKRP Mode-0 (compute A) ---")
    val start0 = System.nanoTime()
    val newA = MTTKRP.computeMode0(tensor, factorB, factorC, sc)
    val time0 = (System.nanoTime() - start0) / 1e9
    
    println(f"Execution time: $time0%.4f seconds")
    println(f"Result: ${newA.numRows}×${newA.rank} factor matrix")
    println(f"Sample values: ${newA.data(0).take(3).map(v => f"$v%.4f").mkString(", ")}")
    
 
    println("\n--- MTTKRP Mode-1 (compute B) ---")
    val start1 = System.nanoTime()
    val newB = MTTKRP.computeMode1(tensor, factorA, factorC, sc)
    val time1 = (System.nanoTime() - start1) / 1e9
    
    println(f"Execution time: $time1%.4f seconds")
    println(f"Result: ${newB.numRows}×${newB.rank} factor matrix")
     
    println("\n--- MTTKRP Mode-2 (compute C) ---")
    val start2 = System.nanoTime()
    val newC = MTTKRP.computeMode2(tensor, factorA, factorB, sc)
    val time2 = (System.nanoTime() - start2) / 1e9
    
    println(f"Execution time: $time2%.4f seconds")
    println(f"Result: ${newC.numRows}×${newC.rank} factor matrix")
    
    println(f"\n--- Performance Summary ---")
    println(f"Mode-0: $time0%.4f s")
    println(f"Mode-1: $time1%.4f s")
    println(f"Mode-2: $time2%.4f s")
    println(f"Total: ${time0 + time1 + time2}%.4f s")
  }
  
  def testCPALS(
    sc: SparkContext,
    dims: (Int, Int, Int),
    rank: Int,
    density: Double,
    iterations: Int
  ): Unit = {
    
    println(s"\n=== CP-ALS Algorithm ===")
    println(s"Tensor: ${dims._1}×${dims._2}×${dims._3}, Rank: $rank")
    println(s"Iterations: $iterations")
    
 
    val tensorData = TensorFormats.generateRandomSparseTensor(dims, density)
    val tensor = sc.parallelize(tensorData)
    val nnz = tensorData.length
    
    println(f"Tensor: $nnz non-zeros (${(1 - nnz.toDouble / (dims._1 * dims._2 * dims._3)) * 100}%.2f%% sparse)")
    
  
    var factorA = TensorFormats.generateRandomFactorMatrix(dims._1, rank, 1)
    var factorB = TensorFormats.generateRandomFactorMatrix(dims._2, rank, 2)
    var factorC = TensorFormats.generateRandomFactorMatrix(dims._3, rank, 3)
    
    val startTotal = System.nanoTime()
    
 
    for (iter <- 1 to iterations) {
      println(f"\n--- Iteration $iter ---")
      val iterStart = System.nanoTime()
      
 
      factorA = MTTKRP.computeMode0(tensor, factorB, factorC, sc)
      factorB = MTTKRP.computeMode1(tensor, factorA, factorC, sc)
      factorC = MTTKRP.computeMode2(tensor, factorA, factorB, sc)
      
      val iterTime = (System.nanoTime() - iterStart) / 1e9
      
 
      val error = MTTKRP.computeError(tensor, factorA, factorB, factorC, sc)
      
      println(f"Iteration time: $iterTime%.4f seconds")
      println(f"Reconstruction error: ${error * 100}%.4f%%")
    }
    
    val totalTime = (System.nanoTime() - startTotal) / 1e9
    
    println(f"\n=== CP-ALS Complete ===")
    println(f"Total time: $totalTime%.4f seconds")
    println(f"Average time per iteration: ${totalTime / iterations}%.4f seconds")
    
 
    println(f"\n--- Final Factor Matrices ---")
    println(f"A: ${factorA.numRows}×${factorA.rank}")
    println(f"B: ${factorB.numRows}×${factorB.rank}")
    println(f"C: ${factorC.numRows}×${factorC.rank}")
    
    val finalError = MTTKRP.computeError(tensor, factorA, factorB, factorC, sc)
    println(f"\nFinal reconstruction error: ${finalError * 100}%.4f%%")
  }
}