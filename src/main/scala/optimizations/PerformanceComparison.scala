package optimizations

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import operations._
import common.COOEntry  // Import from common

object PerformanceComparison {
  
  def compareSpMVDense(
    matrix: RDD[COOEntry],
    vector: Array[Double],
    sc: SparkContext
  ): Unit = {
    
    println("\n" + "=" * 60)
    println("PERFORMANCE COMPARISON: SpMV Dense")
    println("=" * 60)
    
    SpMVDense.multiply(matrix, vector, sc).count()
    
    val naiveStart = System.nanoTime()
    val naiveResult = SpMVDense.multiply(matrix, vector, sc)
    val naiveCount = naiveResult.count()
    val naiveTime = (System.nanoTime() - naiveStart) / 1e9
    
    println(f"\nNaive Implementation:")
    println(f"  Execution time: $naiveTime%.4f seconds")
    println(f"  Result size: $naiveCount elements")
    
    val optimizedStart = System.nanoTime()
    val optimizedResult = OptimizedOperations.optimizedSpMVDense(
      matrix, vector, sc, numPartitions = 4, cacheMatrix = false
    )
    val optimizedCount = optimizedResult.count()
    val optimizedTime = (System.nanoTime() - optimizedStart) / 1e9
    
    println(f"\nOptimized Implementation:")
    println(f"  Execution time: $optimizedTime%.4f seconds")
    println(f"  Result size: $optimizedCount elements")
    
    val speedup = naiveTime / optimizedTime
    println(f"\nSpeedup: ${speedup}x")
    
    val naiveArray = naiveResult.collect().sortBy(_._1)
    val optimizedArray = optimizedResult.collect().sortBy(_._1)
    
    val correct = naiveArray.zip(optimizedArray).forall {
      case ((r1, v1), (r2, v2)) => 
        r1 == r2 && math.abs(v1 - v2) < 1e-6
    }
    
    println(s"Results match: $correct")
  }
  
  def analyzeShuffleStats(
    matrix: RDD[COOEntry],
    description: String
  ): Unit = {
    
    println(s"\n=== Shuffle Analysis: $description ===")
    
    val numPartitions = matrix.getNumPartitions
    println(s"Number of partitions: $numPartitions")
    
    val partitionSizes = matrix.mapPartitionsWithIndex { (idx, iter) =>
      Iterator((idx, iter.size))
    }.collect().sortBy(_._1)
    
    println("\nElements per partition:")
    partitionSizes.foreach { case (idx, size) =>
      val bar = "=" * (size / 5)
      println(f"  Partition $idx: $size%4d $bar")
    }
    
    val sizes = partitionSizes.map(_._2)
    val avgSize = sizes.sum.toDouble / sizes.length
    val maxSize = sizes.max
    val minSize = sizes.min
    val imbalance = (maxSize - minSize).toDouble / avgSize
    
    println(f"\nLoad Balance Statistics:")
    println(f"  Average size: $avgSize%.1f")
    println(f"  Max size: $maxSize")
    println(f"  Min size: $minSize")
    println(f"  Imbalance ratio: $imbalance%.2f")
    
    if (imbalance > 0.5) {
      println("  ⚠️  High imbalance - consider range partitioning")
    } else {
      println("  ✓ Good load balance")
    }
  }
  
  def comparePartitioningStrategies(
    matrix: RDD[COOEntry],
    numRows: Int,
    sc: SparkContext
  ): Unit = {
    
    println("\n" + "=" * 60)
    println("PARTITIONING STRATEGY COMPARISON")
    println("=" * 60)
    
    println("\n1. Default Hash Partitioning:")
    analyzeShuffleStats(matrix, "Default")
    
    println("\n2. Custom Row Partitioning:")
    val rowPartitioner = new RowPartitioner(4)
    val rowPartitioned = matrix
      .map(entry => (entry.row, entry))
      .partitionBy(rowPartitioner)
      .map { case (_, entry) => entry }
    analyzeShuffleStats(rowPartitioned, "Row Partitioned")
    
    println("\n3. Range Row Partitioning:")
    val rangePartitioner = new RangeRowPartitioner(4, numRows)
    val rangePartitioned = matrix
      .map(entry => (entry.row, entry))
      .partitionBy(rangePartitioner)
      .map { case (_, entry) => entry }
    analyzeShuffleStats(rangePartitioned, "Range Partitioned")
  }
  
  def demonstrateCaching(
    matrix: RDD[COOEntry],
    vector: Array[Double],
    sc: SparkContext,
    numIterations: Int = 3
  ): Unit = {
    
    println("\n" + "=" * 60)
    println("CACHING DEMONSTRATION")
    println("=" * 60)
    
    println(s"\nPerforming $numIterations SpMV operations...")
    
    println("\nWithout Caching:")
    val noCacheStart = System.nanoTime()
    for (i <- 0 until numIterations) {
      val result = SpMVDense.multiply(matrix, vector, sc)
      result.count()
    }
    val noCacheTime = (System.nanoTime() - noCacheStart) / 1e9
    println(f"  Total time: $noCacheTime%.4f seconds")
    println(f"  Average per iteration: ${noCacheTime / numIterations}%.4f seconds")
    
    println("\nWith Caching:")
    val cachedMatrix = matrix.cache()
    cachedMatrix.count()
    
    val cacheStart = System.nanoTime()
    for (i <- 0 until numIterations) {
      val result = SpMVDense.multiply(cachedMatrix, vector, sc)
      result.count()
    }
    val cacheTime = (System.nanoTime() - cacheStart) / 1e9
    println(f"  Total time: $cacheTime%.4f seconds")
    println(f"  Average per iteration: ${cacheTime / numIterations}%.4f seconds")
    
    cachedMatrix.unpersist()
    
    val speedup = noCacheTime / cacheTime
    println(f"\nSpeedup from caching: ${speedup}x")
    println(f"Time saved: ${noCacheTime - cacheTime}%.4f seconds")
  }
}