import org.apache.spark.{SparkConf, SparkContext}
import adv_optimizations.AlgebraicOptimizations
import common.DataLoaders

object AlgebraicOptimizationsDemo {
  
  def main(args: Array[String]): Unit = {
    println("=" * 70)
    println("ALGEBRAIC OPTIMIZATIONS DEMONSTRATION")
    println("=" * 70)
    
    val conf = new SparkConf()
      .setAppName("AlgebraicOptimizationsDemo")
      .setMaster("local[*]")
    
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    
    try {
       
      val (matrix, numRows, numCols, nnz) = 
        DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/large/sparse_matrix_large.mtx")
      
      val (vector, vecSize) = 
        DataLoaders.loadDenseVector(sc, "data/raw-format/large/dense_vector_large.txt")
      
 
      AlgebraicOptimizations.demonstrateAlgebraicOptimizations(
        matrix, vector, numRows, numCols, sc
      )
      
    
      println(AlgebraicOptimizations.getOptimizationSummary())
      
    } finally {
      sc.stop()
    }
  }
}