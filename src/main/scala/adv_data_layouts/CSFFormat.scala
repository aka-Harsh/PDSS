package adv_data_layouts

import org.apache.spark.rdd.RDD
import common.COOEntry
import scala.collection.mutable

 
case class CSFMatrix(
  fiberRows: Array[Int],                    
  fiberCols: Array[Array[Int]],         
  fiberValues: Array[Array[Double]],      
  numRows: Int,
  numCols: Int
) {
  
  def nnz: Int = fiberValues.map(_.length).sum
  
  
  def getRow(row: Int): Array[(Int, Double)] = {
     
    val fiberIdx = fiberRows.indexOf(row)
    
    if (fiberIdx >= 0) {
      fiberCols(fiberIdx).zip(fiberValues(fiberIdx))
    } else {
      Array.empty
    }
  }
 
  def apply(row: Int, col: Int): Double = {
    val fiberIdx = fiberRows.indexOf(row)
    
    if (fiberIdx >= 0) {
      val colIdx = fiberCols(fiberIdx).indexOf(col)
      if (colIdx >= 0) {
        return fiberValues(fiberIdx)(colIdx)
      }
    }
    0.0
  }
  
  def printStats(): Unit = {
    println(s"\n=== CSF Matrix Statistics ===")
    println(f"Dimensions: $numRows x $numCols")
    println(f"Non-zeros: $nnz")
    println(f"Non-empty rows (fibers): ${fiberRows.length}")
    println(f"Sparsity: ${nnz.toDouble / (numRows * numCols) * 100}%.2f%%")
    println(f"Compression ratio: ${fiberRows.length.toDouble / numRows * 100}%.1f%% of rows are non-empty")
    
  
    val fiberSizes = fiberValues.map(_.length)
    println(f"Average elements per fiber: ${fiberSizes.sum.toDouble / fiberSizes.length}%.2f")
    println(f"Max elements in a fiber: ${fiberSizes.max}")
  }
  
 
  def visualize(): Unit = {
    println("\nCSF Matrix Structure:")
    println("=" * 60)
    
    fiberRows.zipWithIndex.foreach { case (row, fiberIdx) =>
      println(f"Fiber $fiberIdx (Row $row):")
      println(f"  Columns: ${fiberCols(fiberIdx).mkString(", ")}")
      println(f"  Values:  ${fiberValues(fiberIdx).map(v => f"$v%.3f").mkString(", ")}")
    }
  }
}

object CSFFormat {
  
   
  def fromCOO(cooRDD: RDD[COOEntry], numRows: Int, numCols: Int): CSFMatrix = {
 
    val byRow = cooRDD.collect()
      .groupBy(_.row)
      .toSeq
      .sortBy(_._1)
    
    val fiberRows = byRow.map(_._1).toArray
    val fiberCols = byRow.map { case (_, entries) =>
      entries.map(_.col).sorted.toArray
    }.toArray
    
    val fiberValues = byRow.map { case (_, entries) =>
      entries.sortBy(_.col).map(_.value).toArray
    }.toArray
    
    CSFMatrix(fiberRows, fiberCols, fiberValues, numRows, numCols)
  }
  
   
  def createExample(): CSFMatrix = {
     
    val fiberRows = Array(0, 1, 2, 3)
    val fiberCols = Array(
      Array(0, 1, 3),    
      Array(1),         
      Array(0, 2),    
      Array(3)     
    )
    val fiberValues = Array(
      Array(1.0, 2.0, 3.0),
      Array(4.0),
      Array(5.0, 6.0),
      Array(7.0)
    )
    
    CSFMatrix(fiberRows, fiberCols, fiberValues, 4, 4)
  }
}