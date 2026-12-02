package operations

import org.apache.spark.rdd.RDD
import common.{COOEntry, SparseVectorEntry}  // Import from common - REMOVE any case class definitions

object SpMVSparse {
  
 
  def multiply(
    matrix: RDD[COOEntry],
    vector: RDD[SparseVectorEntry]
  ): RDD[(Int, Double)] = {
    
    val matrixByCol: RDD[(Int, (Int, Double))] = matrix.map { entry =>
      (entry.col, (entry.row, entry.value))
    }
    
    val vectorByIndex: RDD[(Int, Double)] = vector.map { entry =>
      (entry.index, entry.value)
    }
    
    val joined: RDD[(Int, ((Int, Double), Double))] = 
      matrixByCol.join(vectorByIndex)
    
    val products: RDD[(Int, Double)] = joined.map { 
      case (col, ((row, matrixValue), vectorValue)) =>
        (row, matrixValue * vectorValue)
    }
    
    val result: RDD[(Int, Double)] = products.reduceByKey(_ + _)
    
    result
  }
}