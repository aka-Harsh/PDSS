package operations

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import common.COOEntry
import adv_data_layouts.{CSRFormat, CSRMatrix, CSCFormat, CSCMatrix}

object SpMMSparseOptimized {
  
  def multiplyCSR_CSC(
    matrixA_COO: RDD[COOEntry],
    matrixB_COO: RDD[COOEntry],
    numRowsA: Int,
    numColsA: Int,
    numColsB: Int
  ): RDD[COOEntry] = {
    
    val sc = matrixA_COO.sparkContext  // ✅ Extract from RDD
    
    // Convert A to CSR (row-wise access)
    val csrA = CSRFormat.fromCOO(matrixA_COO, numRowsA, numColsA)
    
    // Convert B to CSC (column-wise access)
    val cscB = CSCFormat.fromCOO(matrixB_COO, numColsA, numColsB)
    
    val results = scala.collection.mutable.ArrayBuffer[COOEntry]()
    
    for (i <- 0 until numRowsA) {
      val rowStartA = csrA.rowPtr(i)
      val rowEndA = csrA.rowPtr(i + 1)
      
      for (k <- 0 until numColsB) {
        val colStartB = cscB.colPtr(k)
        val colEndB = cscB.colPtr(k + 1)
        
        var sum = 0.0
        var idxA = rowStartA
        var idxB = colStartB
        
        while (idxA < rowEndA && idxB < colEndB) {
          val jA = csrA.colIdx(idxA)
          val jB = cscB.rowIdx(idxB)
          
          if (jA == jB) {
            sum += csrA.values(idxA) * cscB.values(idxB)
            idxA += 1
            idxB += 1
          } else if (jA < jB) {
            idxA += 1
          } else {
            idxB += 1
          }
        }
        
        if (math.abs(sum) > 1e-10) {
          results += COOEntry(i, k, sum)
        }
      }
    }
    
    sc.parallelize(results.toSeq)
  }
}