package operations

import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import org.apache.spark.broadcast.Broadcast
import common.COOEntry  // Import from common - REMOVE any case class definition below

object SpMVDense {
  
 
  def multiply(
    matrix: RDD[COOEntry], 
    vector: Array[Double],
    sc: SparkContext
  ): RDD[(Int, Double)] = {
    
    val broadcastVector: Broadcast[Array[Double]] = sc.broadcast(vector)
    
    val partialProducts: RDD[(Int, Double)] = matrix.map { entry =>
      val vectorValue = broadcastVector.value(entry.col)
      val product = entry.value * vectorValue
      (entry.row, product)
    }
    
    val result: RDD[(Int, Double)] = partialProducts.reduceByKey(_ + _)
    
    broadcastVector.unpersist()
    
    result
  }
   
  def toDenseArray(resultRDD: RDD[(Int, Double)], size: Int): Array[Double] = {
    val result = Array.fill(size)(0.0)
    resultRDD.collect().foreach { case (row, value) =>
      result(row) = value
    }
    result
  }
}