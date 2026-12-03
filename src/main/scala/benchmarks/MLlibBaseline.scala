package benchmarks


import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.{Vector, Vectors, SparseVector => MLlibSparseVector}
import org.apache.spark.mllib.linalg.distributed.{CoordinateMatrix, MatrixEntry, IndexedRowMatrix, IndexedRow}
import common.COOEntry

/**
 * MLlib-based implementations for comparison
 * Uses Spark's production machine learning library
 */
object MLlibBaseline {
  
  /**
   * Convert our COO format to MLlib's CoordinateMatrix
   */
  def toMLlibCoordinateMatrix(
    cooRDD: RDD[COOEntry],
    numRows: Long,
    numCols: Long
  ): CoordinateMatrix = {
    
    val entries = cooRDD.map { entry =>
      new MatrixEntry(entry.row, entry.col, entry.value)
    }
    
    new CoordinateMatrix(entries, numRows, numCols)
  }
  
  /**
   * Convert to IndexedRowMatrix (better for SpMV)
   */
  def toMLlibIndexedRowMatrix(
    cooRDD: RDD[COOEntry],
    numRows: Int,
    numCols: Int
  ): IndexedRowMatrix = {
    
    // Group by row and create sparse vectors
    val rows = cooRDD
      .groupBy(_.row)
      .map { case (rowIdx, entries) =>
        val indices = entries.map(_.col).toArray
        val values = entries.map(_.value).toArray
        
        // Sort by column index (required for SparseVector)
        val sorted = indices.zip(values).sortBy(_._1)
        val sortedIndices = sorted.map(_._1)
        val sortedValues = sorted.map(_._2)
        
        IndexedRow(rowIdx, Vectors.sparse(numCols, sortedIndices, sortedValues))
      }
    
    new IndexedRowMatrix(rows, numRows, numCols)
  }
  
  /**
   * SpMV using MLlib's IndexedRowMatrix
   * This is the most optimized MLlib approach
   */
    def spMVDense(
    matrix: IndexedRowMatrix,
    vector: Array[Double]
    ): Array[Double] = {
    
    val denseVector = Vectors.dense(vector)
    
    // MLlib doesn't have direct vector multiply, so we use rows
    val result = Array.ofDim[Double](matrix.numRows().toInt)
    
    matrix.rows.collect().foreach { row =>
        val dotProduct = row.vector.toArray.zip(vector).map { case (a, b) => a * b }.sum
        result(row.index.toInt) = dotProduct
    }
    
    result
    }
  
  /**
   * SpMV with sparse vector
   */
/**
 * SpMV with sparse vector
 */
    def spMVSparse(
    matrix: IndexedRowMatrix,
    sparseVector: RDD[(Int, Double)],
    vectorSize: Int
    ): Array[(Int, Double)] = {
    
    // Convert sparse vector to map for efficient lookup
    val vectorMap = sparseVector.collect().toMap
    
    // Compute result
    val result = matrix.rows.map { row =>
        var sum = 0.0
        row.vector.toSparse.indices.zip(row.vector.toSparse.values).foreach { case (colIdx, matValue) =>
        if (vectorMap.contains(colIdx)) {
            sum += matValue * vectorMap(colIdx)
        }
        }
        (row.index.toInt, sum)
    }.filter(_._2 != 0.0).collect()
    
    result
    }
  
  /**
   * SpMM using MLlib's BlockMatrix
   * Note: This is less optimized than custom RDD for sparse × dense
   */
  def spMMDense(
    coordMatrix: CoordinateMatrix,
    denseMatrix: Array[Array[Double]],
    sc: SparkContext
  ): CoordinateMatrix = {
    
    val numRows = denseMatrix.length
    val numCols = if (numRows > 0) denseMatrix(0).length else 0
    
    // Convert dense matrix to CoordinateMatrix
    val denseEntries = sc.parallelize(
      for {
        i <- 0 until numRows
        j <- 0 until numCols
      } yield new MatrixEntry(i, j, denseMatrix(i)(j))
    )
    
    val denseCoordMatrix = new CoordinateMatrix(denseEntries, numRows, numCols)
    
    // Convert to BlockMatrix for multiplication
    val blockSize = 1024
    val blockA = coordMatrix.toBlockMatrix(blockSize, blockSize)
    val blockB = denseCoordMatrix.toBlockMatrix(blockSize, blockSize)
    
    // Multiply and convert back
    val result = blockA.multiply(blockB)
    result.toCoordinateMatrix()
  }
  
  /**
   * Measure execution time
   */
  def timeOperation[T](name: String)(operation: => T): (T, Double) = {
    println(s"\nExecuting: $name")
    val start = System.nanoTime()
    val result = operation
    val elapsed = (System.nanoTime() - start) / 1e9
    println(f"Completed in $elapsed%.4f seconds")
    (result, elapsed)
  }
}