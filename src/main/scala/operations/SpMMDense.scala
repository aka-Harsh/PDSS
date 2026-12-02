package operations

import org.apache.spark.rdd.RDD
import common.COOEntry  // Import from common - REMOVE any case class definition

object SpMMDense {
  
  
  def multiply(
    sparseMatrix: RDD[COOEntry],
    denseMatrix: RDD[(Int, Array[Double])],
    numColsB: Int
  ): RDD[COOEntry] = {
    
    val sparseByCol: RDD[(Int, (Int, Double))] = sparseMatrix.map { entry =>
      (entry.col, (entry.row, entry.value))
    }
    
    val joined: RDD[(Int, ((Int, Double), Array[Double]))] = 
      sparseByCol.join(denseMatrix)
    
    val products: RDD[((Int, Int), Double)] = joined.flatMap { 
      case (k, ((aRow, aValue), bRow)) =>
        bRow.zipWithIndex.map { case (bValue, bCol) =>
          val product = aValue * bValue
          ((aRow, bCol), product)
        }
    }
    
    val summed: RDD[((Int, Int), Double)] = products.reduceByKey(_ + _)
    
    val result: RDD[COOEntry] = summed.map { 
      case ((row, col), value) => COOEntry(row, col, value)
    }
    
    result
  }
}