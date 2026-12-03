package adv_data_layouts

import org.apache.spark.rdd.RDD
import common.COOEntry

 
case class CSCMatrix(
  colPtr: Array[Int],       
  rowIdx: Array[Int],      
  values: Array[Double],    
  numRows: Int,
  numCols: Int
)

object CSCFormat {
  
 
  def fromCOO(
    cooRDD: RDD[COOEntry],
    numRows: Int,
    numCols: Int
  ): CSCMatrix = {
 
    val sorted = cooRDD.collect().sortBy(e => (e.col, e.row))
    
    val colPtr = new Array[Int](numCols + 1)
    val rowIdx = sorted.map(_.row)
    val values = sorted.map(_.value)
    
 
    var currentCol = 0
    sorted.zipWithIndex.foreach { case (entry, idx) =>
      while (currentCol < entry.col) {
        currentCol += 1
        colPtr(currentCol) = idx
      }
    }
 
    while (currentCol < numCols) {
      currentCol += 1
      colPtr(currentCol) = sorted.length
    }
    
    CSCMatrix(colPtr, rowIdx, values, numRows, numCols)
  }
}