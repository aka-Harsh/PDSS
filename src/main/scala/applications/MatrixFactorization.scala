package applications

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD
import common.COOEntry
import adv_data_layouts.{CSRFormat, CSRMatrix}
import scala.util.Random

 
object MatrixFactorization {
  
  case class Rating(user: Int, item: Int, rating: Double)
  
  
  def generateRatingData(
    numUsers: Int,
    numItems: Int,
    sparsity: Double,
    seed: Long = 42
  ): RDD[COOEntry] = {
    
    val random = new Random(seed)
    val numRatings = (numUsers * numItems * sparsity).toInt
    
    val ratings = (0 until numRatings).map { _ =>
      COOEntry(
        random.nextInt(numUsers),
        random.nextInt(numItems),
        1.0 + random.nextDouble() * 4.0  // Ratings 1-5
      )
    }
    
    SparkContext.getOrCreate().parallelize(ratings)
  }
  
  def initializeFactors(
    numRows: Int,
    rank: Int,
    seed: Long = 42
  ): Array[Array[Double]] = {
    val random = new Random(seed)
    Array.fill(numRows, rank)(random.nextDouble())
  }
  
   
  def updateUserFactors(
    ratings: RDD[COOEntry],
    itemFactors: Array[Array[Double]],
    lambda: Double,   
    rank: Int,
    numUsers: Int,
    sc: SparkContext
  ): Array[Array[Double]] = {
    
    val bItemFactors = sc.broadcast(itemFactors)
    
    
    val userRatings = ratings
      .map(r => (r.row, (r.col, r.value)))
      .groupByKey()
    
 
    val userFactorsRDD = userRatings.map { case (userId, items) =>
      val itemsList = items.toArray
      val n = itemsList.length
      
      
      val VtV = Array.fill(rank, rank)(0.0)
      val Vtr = Array.fill(rank)(0.0)
      
      itemsList.foreach { case (itemId, rating) =>
        val vItem = bItemFactors.value(itemId)
        
        // V^T V
        for (i <- 0 until rank; j <- 0 until rank) {
          VtV(i)(j) += vItem(i) * vItem(j)
        }
        
        // V^T r
        for (i <- 0 until rank) {
          Vtr(i) += vItem(i) * rating
        }
      }
      
     
      for (i <- 0 until rank) {
        VtV(i)(i) += lambda
      }
      
       
      val userFactor = solveLinearSystem(VtV, Vtr, rank)
      (userId, userFactor)
    }
    
     
    val userFactorsMap = userFactorsRDD.collect().toMap
    
 
    (0 until numUsers).map { userId =>
      userFactorsMap.getOrElse(userId, Array.fill(rank)(0.1))
    }.toArray
  }
  
   
  def solveLinearSystem(
    A: Array[Array[Double]],
    b: Array[Double],
    n: Int
  ): Array[Double] = {
    
    val Aug = A.map(_.clone()).zip(b).map { case (row, bi) =>
      row :+ bi
    }
    
  
    for (i <- 0 until n) {
 
      val pivot = Aug(i)(i)
      if (math.abs(pivot) < 1e-10) {
        return Array.fill(n)(0.1)  
      }
 
      for (j <- i + 1 until n) {
        val factor = Aug(j)(i) / pivot
        for (k <- i until n + 1) {
          Aug(j)(k) -= factor * Aug(i)(k)
        }
      }
    }
    
    
    val x = Array.fill(n)(0.0)
    for (i <- (n - 1) to 0 by -1) {
      var sum = Aug(i)(n)
      for (j <- i + 1 until n) {
        sum -= Aug(i)(j) * x(j)
      }
      x(i) = sum / Aug(i)(i)
    }
    
    x
  }
    
  def computeRMSE(
    ratings: RDD[COOEntry],
    userFactors: Array[Array[Double]],
    itemFactors: Array[Array[Double]],
    sc: SparkContext
  ): Double = {
    
    val bUserFactors = sc.broadcast(userFactors)
    val bItemFactors = sc.broadcast(itemFactors)
    
    val errors = ratings.map { r =>
      val prediction = bUserFactors.value(r.row)
        .zip(bItemFactors.value(r.col))
        .map { case (u, v) => u * v }
        .sum
      
      val error = r.value - prediction
      error * error
    }
    
    val mse = errors.sum() / ratings.count()
    math.sqrt(mse)
  }
  
   
  def runALS(
    ratings: RDD[COOEntry],
    numUsers: Int,
    numItems: Int,
    rank: Int,
    numIterations: Int,
    lambda: Double,
    sc: SparkContext
  ): (Array[Array[Double]], Array[Array[Double]]) = {
    
    println(f"\n=== Matrix Factorization (ALS) ===")
    println(f"Users: $numUsers, Items: $numItems, Rank: $rank")
    println(f"Iterations: $numIterations, Lambda: $lambda")
    
     
    var userFactors = initializeFactors(numUsers, rank, seed = 1)
    var itemFactors = initializeFactors(numItems, rank, seed = 2)
    
    val startTime = System.nanoTime()
    
 
    for (iter <- 1 to numIterations) {
      val iterStart = System.nanoTime()
 
      userFactors = updateUserFactors(
        ratings, itemFactors, lambda, rank, numUsers, sc
      )
      
      
      val ratingsT = ratings.map(r => COOEntry(r.col, r.row, r.value))
      itemFactors = updateUserFactors(
        ratingsT, userFactors, lambda, rank, numItems, sc
      )
      
      val iterTime = (System.nanoTime() - iterStart) / 1e9
      
      
      if (iter % 2 == 0) {
        val rmse = computeRMSE(ratings, userFactors, itemFactors, sc)
        println(f"Iteration $iter: RMSE = $rmse%.4f, Time = $iterTime%.3fs")
      }
    }
    
    val totalTime = (System.nanoTime() - startTime) / 1e9
    
    println(f"\n=== Training Complete ===")
    println(f"Total time: $totalTime%.3f seconds")
    println(f"Avg time per iteration: ${totalTime / numIterations}%.3fs")
    
    val finalRMSE = computeRMSE(ratings, userFactors, itemFactors, sc)
    println(f"Final RMSE: $finalRMSE%.4f")
    
    (userFactors, itemFactors)
  }
 
  def recommend(
    userId: Int,
    userFactor: Array[Double],
    itemFactors: Array[Array[Double]],
    topK: Int = 10
  ): Seq[(Int, Double)] = {
    
     val scores = itemFactors.zipWithIndex.map { case (itemFactor, itemId) =>
      val score = userFactor.zip(itemFactor).map { case (u, v) => u * v }.sum
      (itemId, score)
    }
    
     scores.sortBy(-_._2).take(topK)
  }
}