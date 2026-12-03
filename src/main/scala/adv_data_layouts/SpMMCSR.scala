package adv_data_layouts

object SpMMCSR {
  
   
  def multiplyDense(
    csrA: CSRMatrix,
    denseB: Array[Array[Double]]
  ): Array[Array[Double]] = {
    
    val m = csrA.numRows
    val k = csrA.numCols
    val n = denseB(0).length
    
    require(denseB.length == k, s"Dimension mismatch: A has $k cols, B has ${denseB.length} rows")
    
    val result = Array.ofDim[Double](m, n)
    
     
    for (i <- 0 until m) {
      val start = csrA.rowPtr(i)
      val end = csrA.rowPtr(i + 1)
      
       
      for (idx <- start until end) {
        val aValue = csrA.values(idx)
        val col = csrA.colIdx(idx)
        
       
        for (j <- 0 until n) {
          result(i)(j) += aValue * denseB(col)(j)
        }
      }
    }
    
    result
  }
  
   
  def multiplySparse(
    csrA: CSRMatrix,
    csrB: CSRMatrix
  ): CSRMatrix = {
    
    require(csrA.numCols == csrB.numRows, "Dimension mismatch")
    
    val m = csrA.numRows
    val n = csrB.numCols
    
    val resultRows = scala.collection.mutable.ArrayBuffer[Array[(Int, Double)]]()
    
    
    for (i <- 0 until m) {
      val row = scala.collection.mutable.Map[Int, Double]()
      
      val startA = csrA.rowPtr(i)
      val endA = csrA.rowPtr(i + 1)
      
       
      for (idxA <- startA until endA) {
        val aValue = csrA.values(idxA)
        val k = csrA.colIdx(idxA)
  
        val startB = csrB.rowPtr(k)
        val endB = csrB.rowPtr(k + 1)
        
        for (idxB <- startB until endB) {
          val bValue = csrB.values(idxB)
          val j = csrB.colIdx(idxB)
          
          row(j) = row.getOrElse(j, 0.0) + aValue * bValue
        }
      }
      
      resultRows += row.toArray.sortBy(_._1)
    }
    
 
    val rowPtr = new Array[Int](m + 1)
    val colIdxBuilder = scala.collection.mutable.ArrayBuffer[Int]()
    val valuesBuilder = scala.collection.mutable.ArrayBuffer[Double]()
    
    rowPtr(0) = 0
    for (i <- 0 until m) {
      resultRows(i).foreach { case (col, value) =>
        if (math.abs(value) > 1e-10) {
          colIdxBuilder += col
          valuesBuilder += value
        }
      }
      rowPtr(i + 1) = colIdxBuilder.length
    }
    
    CSRMatrix(rowPtr.toArray, colIdxBuilder.toArray, valuesBuilder.toArray, m, n)
  }
}