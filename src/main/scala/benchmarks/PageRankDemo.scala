package benchmarks

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD
import org.apache.spark.graphx.{Graph, VertexId}
import org.apache.spark.graphx.lib.PageRank
import common.{COOEntry, DataLoaders}
import operations.SpMVDense

/**
 * End-to-end evaluation: PageRank algorithm
 * Demonstrates real-world application of SpMV
 */
object PageRankDemo {
  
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
   * MLlib PageRank for comparison
   */
  def mllibPageRank(
    edges: RDD[(VertexId, VertexId)],
    numIterations: Int
  ): Array[Double] = {
    
    println(s"\nRunning MLlib PageRank ($numIterations iterations)...")
    
    val start = System.nanoTime()
    
    // Create graph from edges
    val graph = Graph.fromEdgeTuples(edges, 1.0)
    
    // Run PageRank
    val ranks = PageRank.run(graph, numIterations).vertices
    
    // Collect results
    val ranksArray = ranks.collect().sortBy(_._1).map(_._2)
    
    val elapsed = (System.nanoTime() - start) / 1e9
    println(f"MLlib PageRank completed in $elapsed%.4f seconds")
    
    ranksArray
  }
  
  /**
   * Generate random graph as adjacency matrix
   */
  def generateRandomGraph(
    numNodes: Int,
    avgDegree: Int,
    sc: SparkContext
  ): (RDD[COOEntry], RDD[(VertexId, VertexId)]) = {
    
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
    val edgeRDD = sc.parallelize(edges.map { case (from, to) => (from.toLong, to.toLong) })
    
    println(f"Generated ${cooEntries.size} edges")
    
    (cooRDD, edgeRDD)
  }
  
  /**
   * Run complete PageRank comparison
   */
  def runPageRankDemo(sc: SparkContext, numNodes: Int = 100, numIterations: Int = 10): Unit = {
    println("\n" + "=" * 70)
    println("END-TO-END EVALUATION: PageRank Algorithm")
    println("=" * 70)
    
    val avgDegree = 5
    val (adjacencyMatrix, edges) = generateRandomGraph(numNodes, avgDegree, sc)
    
    // Run custom PageRank
    val customRanks = customPageRank(adjacencyMatrix, numNodes, numIterations, 0.85, sc)
    
    // Run MLlib PageRank
    val mllibRanks = mllibPageRank(edges, numIterations)
    
    // Compare results
    println("\n" + "=" * 70)
    println("COMPARISON")
    println("=" * 70)
    
    println(f"\nTop 10 nodes by PageRank:")
    println(f"${"Rank"}%5s ${"Custom"}%12s ${"MLlib"}%12s ${"Diff"}%12s")
    println("-" * 50)
    
    val customSorted = customRanks.zipWithIndex.sortBy(-_._1).take(10)
    val mllibSorted = mllibRanks.zipWithIndex.sortBy(-_._1).take(10)
    
    customSorted.zip(mllibSorted).zipWithIndex.foreach { case (((cRank, cNode), (mRank, mNode)), i) =>
      val diff = math.abs(cRank - mRank)
      println(f"${i + 1}%5d ${cRank}%12.6f ${mRank}%12.6f ${diff}%12.6f")
    }
    
    // Overall correlation
    val correlation = calculateCorrelation(customRanks, mllibRanks)
    println(f"\nCorrelation between implementations: $correlation%.4f")
    
    if (correlation > 0.95) {
      println("✓ Excellent agreement between implementations")
    } else if (correlation > 0.85) {
      println("⚠ Good agreement with minor differences")
    } else {
      println("✗ Significant differences detected")
    }
  }
  
  def calculateCorrelation(x: Array[Double], y: Array[Double]): Double = {
    val n = x.length
    val meanX = x.sum / n
    val meanY = y.sum / n
    
    val numerator = x.zip(y).map { case (xi, yi) => (xi - meanX) * (yi - meanY) }.sum
    val denomX = math.sqrt(x.map(xi => math.pow(xi - meanX, 2)).sum)
    val denomY = math.sqrt(y.map(yi => math.pow(yi - meanY, 2)).sum)
    
    numerator / (denomX * denomY)
  }
}