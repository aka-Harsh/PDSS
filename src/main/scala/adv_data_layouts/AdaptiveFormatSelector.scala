package adv_data_layouts

import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import common.COOEntry

object AdaptiveFormatSelector {
  
  sealed trait OperationType
  case object SpMVOp extends OperationType
  case object SpMMDenseOp extends OperationType
  case object SpMMSparseOp extends OperationType
  case object TensorOp extends OperationType
  
  sealed trait MatrixFormat
  case object COOFormat extends MatrixFormat
  case object CSRFormat extends MatrixFormat
  case object CSCFormat extends MatrixFormat
  case object CSFFormat extends MatrixFormat

  case class MatrixProfile(
    numRows: Int,
    numCols: Int,
    nnz: Long,
    sparsity: Double,
    avgNNZPerRow: Double,
    maxNNZPerRow: Int,
    isSymmetric: Boolean = false,
    isDiagonal: Boolean = false
  )
  
  def analyzeMatrix(cooRDD: RDD[COOEntry], numRows: Int, numCols: Int): MatrixProfile = {
    val nnz = cooRDD.count()
    val sparsity = nnz.toDouble / (numRows.toLong * numCols)
    
    val rowCounts = cooRDD.map(e => (e.row, 1)).reduceByKey(_ + _).collect()
    val avgNNZPerRow = nnz.toDouble / numRows
    val maxNNZPerRow = if (rowCounts.nonEmpty) rowCounts.map(_._2).max else 0
    
    MatrixProfile(
      numRows, numCols, nnz, sparsity, avgNNZPerRow, maxNNZPerRow
    )
  }
  
  
  def selectFormat(operation: OperationType, profile: MatrixProfile): MatrixFormat = {
    operation match {
      case SpMVOp =>
        
        if (profile.avgNNZPerRow > 10) CSRFormat else COOFormat
        
      case SpMMDenseOp =>
        
        CSRFormat
        
      case SpMMSparseOp =>
        
        if (profile.sparsity < 0.01) CSFFormat else CSRFormat
        
      case TensorOp =>
       
        CSFFormat
    }
  }

  def recommendFormat(
    operation: OperationType,
    profile: MatrixProfile
  ): (MatrixFormat, String) = {
    
    val format = selectFormat(operation, profile)
    
    val explanation = (operation, format) match {
      case (SpMVOp, CSRFormat) =>
        s"CSR recommended: Sequential row access optimal for SpMV. " +
        s"Avg ${profile.avgNNZPerRow}%.1f nnz/row enables efficient iteration."
        
      case (SpMVOp, COOFormat) =>
        s"COO acceptable: Matrix very sparse (${profile.avgNNZPerRow}%.1f nnz/row). " +
        "Conversion overhead exceeds CSR benefits."
        
      case (SpMMDenseOp, CSRFormat) =>
        "CSR optimal: Row-wise computation matches SpMM algorithm."
        
      case (SpMMSparseOp, CSRFormat) =>
        s"CSR recommended: Moderate sparsity (${profile.sparsity * 100}%.2f%%) " +
        "suitable for CSR-based SpMM."
        
      case (SpMMSparseOp, CSFFormat) =>
        s"CSF recommended: Extremely sparse (${profile.sparsity * 100}%.2f%%). " +
        "Hierarchical compression reduces memory and computation."
        
      case (TensorOp, CSFFormat) =>
        "CSF required: Compressed Sparse Fiber format designed for tensor operations."
        
      case _ =>
        s"$format selected for $operation"
    }
    
    (format, explanation)
  }
  
  
  def demonstrateSelection(
    cooRDD: RDD[COOEntry],
    numRows: Int,
    numCols: Int
  ): Unit = {
    
    println("\n" + "=" * 60)
    println("ADAPTIVE FORMAT SELECTION")
    println("=" * 60)
    
    val profile = analyzeMatrix(cooRDD, numRows, numCols)
    
    println("\nMatrix Profile:")
    println(f"  Dimensions: ${profile.numRows} × ${profile.numCols}")
    println(f"  Non-zeros: ${profile.nnz}")
    println(f"  Sparsity: ${profile.sparsity * 100}%.2f%%")
    println(f"  Avg NNZ per row: ${profile.avgNNZPerRow}%.2f")
    println(f"  Max NNZ per row: ${profile.maxNNZPerRow}")
    
    println("\nFormat Recommendations:")
    
    val operations = List(SpMVOp, SpMMDenseOp, SpMMSparseOp, TensorOp)
    
    operations.foreach { op =>
      val (format, explanation) = recommendFormat(op, profile)
      println(f"\n${op}:")
      println(f"  → $format")
      println(f"  Reason: $explanation")
    }
  }
}