package benchmarks

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD
import common.COOEntry
import operations.SpMVDense

/**
 * Simplified PageRank using only our SpMV
 * No GraphX dependency
 */
object PageRankDemoSimple {
  
  /**
   * Custom PageRank implementation using our SpMV
   */
  def customPageRank(
    adjacencyMatrix: RDD[COOEntry],
    numNodes: Int,
    numIterations: Int,
    dampingFactor: Double,
    sc: SparkContext
  ): Array[Double] = {
    
    println(s"\nRunning Custom PageRank ($numIterations iterations)...")
    
    // Initialize ranks
    var ranks = Array.fill(numNodes)(1.0 / numNodes)
    
    val start = System.nanoTime()
    
    for (iter <- 0 until numIterations) {
      // SpMV: ranks = adjacencyMatrix × ranks
      val newRanksRDD = SpMVDense.multiply(adjacencyMatrix, ranks, sc)
      val newRanks = SpMVDense.toDenseArray(newRanksRDD, numNodes)
      
      // Apply damping factor
      ranks = newRanks.map(r => dampingFactor * r + (1 - dampingFactor) / numNodes)
      
      if ((iter + 1) % 5 == 0) {
        val sum = ranks.sum
        println(f"  Iteration ${iter + 1}: rank sum = $sum%.6f")
      }
    }
    
    val elapsed = (System.nanoTime() - start) / 1e9
    println(f"Custom PageRank completed in $elapsed%.4f seconds")
    
    ranks
  }
  
  /**
   * Generate random graph as adjacency matrix
   */
  def generateRandomGraph(
    numNodes: Int,
    avgDegree: Int,
    sc: SparkContext
  ): RDD[COOEntry] = {
    
    println(s"\nGenerating random graph: $numNodes nodes, avg degree $avgDegree")
    
    val random = new scala.util.Random(42)
    val numEdges = numNodes * avgDegree
    
    val edges = (0 until numEdges).map { _ =>
      val from = random.nextInt(numNodes)
      val to = random.nextInt(numNodes)
      (from, to)
    }.distinct
    
    // Normalize: each row sums to 1 (transition probabilities)
    val outDegrees = edges.groupBy(_._1).mapValues(_.size)
    
    val cooEntries = edges.map { case (from, to) =>
      val degree = outDegrees(from)
      COOEntry(to, from, 1.0 / degree)  // Note: transposed for column-stochastic
    }
    
    val cooRDD = sc.parallelize(cooEntries)
    
    println(f"Generated ${cooEntries.size} edges")
    
    cooRDD
  }
  
  /**
   * Run PageRank demo
   */
  def runPageRankDemo(sc: SparkContext, numNodes: Int = 100, numIterations: Int = 10): Unit = {
    println("\n" + "=" * 70)
    println("END-TO-END EVALUATION: PageRank Algorithm (Simplified)")
    println("=" * 70)
    
    val avgDegree = 5
    val adjacencyMatrix = generateRandomGraph(numNodes, avgDegree, sc)
    
    // Run custom PageRank
    val ranks = customPageRank(adjacencyMatrix, numNodes, numIterations, 0.85, sc)
    
    // Display top nodes
    println("\n" + "=" * 70)
    println("TOP 10 NODES BY PAGERANK")
    println("=" * 70)
    
    val topNodes = ranks.zipWithIndex.sortBy(-_._1).take(10)
    
    println(f"${"Rank"}%5s ${"Node"}%6s ${"Score"}%12s")
    println("-" * 30)
    topNodes.zipWithIndex.foreach { case ((score, node), rank) =>
      println(f"${rank + 1}%5d ${node}%6d ${score}%12.6f")
    }
    
    println("\n✓ PageRank demo completed successfully")
  }
}