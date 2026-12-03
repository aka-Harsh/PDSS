import org.apache.spark.{SparkConf, SparkContext}
import applications.MatrixFactorization

object MatrixFactorizationDemo {
  
  def main(args: Array[String]): Unit = {
    
    println("=" * 70)
    println("MATRIX FACTORIZATION - RECOMMENDER SYSTEM")
    println("=" * 70)
    
    val conf = new SparkConf()
      .setAppName("MatrixFactorization")
      .setMaster("local[*]")
    
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    
    try {
      
      val numUsers = 1000
      val numItems = 500
      val sparsity = 0.01  
      val rank = 10       
      val numIterations = 10
      val lambda = 0.1      
      
      println(f"\n=== Dataset Configuration ===")
      println(f"Users: $numUsers")
      println(f"Items: $numItems")
      println(f"Sparsity: ${sparsity * 100}%.1f%% (${(numUsers * numItems * sparsity).toInt} ratings)")
      
       
      val ratings = MatrixFactorization.generateRatingData(
        numUsers, numItems, sparsity
      )
      
      val numRatings = ratings.count()
      println(f"Generated $numRatings ratings")
        
      val (userFactors, itemFactors) = MatrixFactorization.runALS(
        ratings, numUsers, numItems, rank, numIterations, lambda, sc
      )
      
 
      println(f"\n=== Sample Recommendations ===")
      for (userId <- Seq(0, 10, 100)) {
        val recs = MatrixFactorization.recommend(
          userId, userFactors(userId), itemFactors, topK = 5
        )
        
        println(f"\nUser $userId top 5 recommendations:")
        recs.zipWithIndex.foreach { case ((itemId, score), rank) =>
          println(f"  ${rank + 1}. Item $itemId (score: $score%.3f)")
        }
      }
      
      println(f"\n✓ Matrix Factorization completed successfully!")
      
    } finally {
      sc.stop()
    }
  }
}