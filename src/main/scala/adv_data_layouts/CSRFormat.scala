package adv_data_layouts

import org.apache.spark.rdd.RDD
import common.COOEntry

 
case class CSRMatrix(
  rowPtr: Array[Int],      
  colIdx: Array[Int],   
  values: Array[Double],   
  numRows: Int,
  numCols: Int
) {
  
  def nnz: Int = values.length
  
   
  def getRow(row: Int): Array[(Int, Double)] = {
    val start = rowPtr(row)
    val end = rowPtr(row + 1)
    
    (start until end).map { idx =>
      (colIdx(idx), values(idx))
    }.toArray
  }
  
  def apply(row: Int, col: Int): Double = {
    val start = rowPtr(row)
    val end = rowPtr(row + 1)
    
    for (idx <- start until end) {
      if (colIdx(idx) == col) {
        return values(idx)
      }
    }
    0.0  
  }
  
  
  def printStats(): Unit = {
    println(s"\n=== CSR Matrix Statistics ===")
    println(f"Dimensions: $numRows x $numCols")
    println(f"Non-zeros: $nnz")
    println(f"Sparsity: ${nnz.toDouble / (numRows * numCols) * 100}%.2f%%")
    
 
    val rowSizes = (0 until numRows).map(i => rowPtr(i + 1) - rowPtr(i))
    println(f"Average non-zeros per row: ${rowSizes.sum.toDouble / numRows}%.2f")
    println(f"Max non-zeros in a row: ${rowSizes.max}")
    println(f"Min non-zeros in a row: ${rowSizes.min}")
  }
  
  def visualize(): Unit = {
    if (numRows > 20 || numCols > 20) {
      println("Matrix too large to visualize")
      return
    }
    
    println("\nCSR Matrix Visualization:")
    for (i <- 0 until numRows) {
      print(f"Row $i%2d: [")
      for (j <- 0 until numCols) {
        val value = apply(i, j)
        if (value != 0.0) {
          print(f"$value%6.2f ")
        } else {
          print("   .   ")
        }
      }
      println("]")
    }
  }
}

object CSRFormat {
  
  def fromCOO(cooRDD: RDD[COOEntry], numRows: Int, numCols: Int): CSRMatrix = {
     
    val sorted = cooRDD.collect().sortBy(e => (e.row, e.col))
    
    val rowPtr = new Array[Int](numRows + 1)
    val colIdx = sorted.map(_.col)
    val values = sorted.map(_.value)
    
     
    var currentRow = 0
    sorted.zipWithIndex.foreach { case (entry, idx) =>
      while (currentRow < entry.row) {
        currentRow += 1
        rowPtr(currentRow) = idx
      }
    }
     
    while (currentRow < numRows) {
      currentRow += 1
      rowPtr(currentRow) = sorted.length
    }
    
    CSRMatrix(rowPtr, colIdx, values, numRows, numCols)
  }
  
   
  def createExample(): CSRMatrix = {
     
    val rowPtr = Array(0, 3, 4, 6, 7)
    val colIdx = Array(0, 1, 3,  1,  0, 2,  3)
    val values = Array(1.0, 2.0, 3.0,  4.0,  5.0, 6.0,  7.0)
    
    CSRMatrix(rowPtr, colIdx, values, 4, 4)
  }
}