package operations

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import common.COOEntry
import adv_data_layouts.{CSRFormat, CSRMatrix}

 
object SpMMDenseCSR {
  
  def multiply(
    cooMatrix: RDD[COOEntry],
    denseMatrix: Array[Array[Double]], 
    numRows: Int,
    numCols: Int,
    numColsB: Int,
    sc: SparkContext   
  ): Array[Array[Double]] = {
    
     
    val csr = CSRFormat.fromCOO(cooMatrix, numRows, numCols)
    
   
    val result = Array.fill(numRows, numColsB)(0.0)
    
 
    for (i <- 0 until numRows) {
      val rowStart = csr.rowPtr(i)
      val rowEnd = csr.rowPtr(i + 1)
      
      // For each non-zero in row i
      for (idx <- rowStart until rowEnd) {
        val j = csr.colIdx(idx)
        val aVal = csr.values(idx)
        
         
        for (k <- 0 until numColsB) {
          result(i)(k) += aVal * denseMatrix(j)(k)
        }
      }
    }
    
    result
  }
}