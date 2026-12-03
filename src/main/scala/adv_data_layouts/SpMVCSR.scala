package adv_data_layouts

import org.apache.spark.SparkContext
import org.apache.spark.broadcast.Broadcast

object SpMVCSR {
  
   
  def multiply(
    csr: CSRMatrix,
    vector: Array[Double],
    sc: SparkContext
  ): Array[Double] = {
    
    require(csr.numCols == vector.length, 
      s"Dimension mismatch: matrix has ${csr.numCols} cols, vector has ${vector.length} elements")
    
    val result = new Array[Double](csr.numRows)
    
    // Broadcast vector for efficient access
    val broadcastVector = sc.broadcast(vector)
    
    // Parallelize row computation using Spark
    val rowIndices = sc.parallelize(0 until csr.numRows)
    
    val rowResults = rowIndices.map { row =>
      val start = csr.rowPtr(row)
      val end = csr.rowPtr(row + 1)
      
      var sum = 0.0
      for (idx <- start until end) {
        sum += csr.values(idx) * broadcastVector.value(csr.colIdx(idx))
      }
      
      (row, sum)
    }.collect()
    
    // Collect results
    rowResults.foreach { case (row, value) =>
      result(row) = value
    }
    
    broadcastVector.unpersist()
    
    result
  }
  
  /**
   * Local (non-Spark) version for comparison
   */
  def multiplyLocal(csr: CSRMatrix, vector: Array[Double]): Array[Double] = {
    require(csr.numCols == vector.length, "Dimension mismatch")
    
    val result = new Array[Double](csr.numRows)
    
    for (row <- 0 until csr.numRows) {
      val start = csr.rowPtr(row)
      val end = csr.rowPtr(row + 1)
      
      var sum = 0.0
      for (idx <- start until end) {
        sum += csr.values(idx) * vector(csr.colIdx(idx))
      }
      
      result(row) = sum
    }
    
    result
  }
}