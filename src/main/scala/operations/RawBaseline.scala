package operations

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import common.COOEntry
import tensor.{TensorCOO, FactorMatrix}
 
object RawBaseline {
   
  def rawSpMV(
    matrix: RDD[COOEntry],
    vector: Array[Double],
    sc: SparkContext
  ): RDD[(Int, Double)] = {
     
    matrix
      .map { entry =>
        (entry.row, entry.value * vector(entry.col))
      }
      .reduceByKey(_ + _)
  }
  
   
  def rawSpMMDense(
    sparseMatrix: RDD[COOEntry],
    denseMatrix: RDD[(Int, Array[Double])],
    numColsB: Int
  ): RDD[COOEntry] = {
    
    
    val expanded = sparseMatrix.flatMap { entry =>
      (0 until numColsB).map { k =>
        ((entry.col, k), (entry.row, entry.value))
      }
    }
    
    val denseExpanded = denseMatrix.flatMap { case (row, values) =>
      values.zipWithIndex.map { case (value, k) =>
        ((row, k), value)
      }
    }
    
     
    expanded.join(denseExpanded)
      .map { case ((j, k), ((i, aVal), bVal)) =>  
        ((i, k), aVal * bVal)
      }
      .reduceByKey(_ + _)
      .map { case ((i, k), value) =>
        COOEntry(i, k, value)
      }
  }
  
   
  def rawSpMMSparse(
    matrixA: RDD[COOEntry],
    matrixB: RDD[COOEntry],
    numRows: Int,
    innerDim: Int,
    numCols: Int
  ): RDD[COOEntry] = {
    
    
    val keyedA = matrixA.map { entry =>
      (entry.col, (entry.row, entry.value))
    }
    
    val keyedB = matrixB.map { entry =>
      (entry.row, (entry.col, entry.value))
    }
    
    
    keyedA.join(keyedB)
      .map { case (j, ((i, valA), (k, valB))) =>
        ((i, k), valA * valB)
      }
      .reduceByKey(_ + _)
      .filter { case (_, value) => math.abs(value) > 1e-10 }
      .map { case ((row, col), value) =>
        COOEntry(row, col, value)
      }
  }
  
  
  def rawMTTKRP(
    tensor: RDD[TensorCOO],   
    factorB: FactorMatrix,
    factorC: FactorMatrix,
    sc: SparkContext
  ): FactorMatrix = {
    
    val rank = factorB.rank
    
     
    val contributions = tensor.flatMap { entry =>
      (0 until rank).map { r =>
        val contribution = entry.value * 
                          factorB.data(entry.j)(r) * 
                          factorC.data(entry.k)(r)
        ((entry.i, r), contribution)
      }
    }
    
    val aggregated = contributions.reduceByKey(_ + _)
    
    val resultData = Array.fill(factorB.numRows, rank)(0.0)
    aggregated.collect().foreach { case ((i, r), value) =>
      resultData(i)(r) = value
    }
    
    FactorMatrix(resultData, factorB.numRows, rank)
  }
}