import scala.util.Random
import java.io.PrintWriter
import java.io.File

object DataGenerator {
  
 
  def generateSparseMatrix(rows: Int, cols: Int, density: Double, filename: String): Unit = {
    val random = new Random(42) // Fixed seed for reproducibility
    val writer = new PrintWriter(new File(filename))
    
    writer.println("%%MatrixMarket matrix coordinate real general")
    writer.println(s"$rows $cols ${(rows * cols * density).toInt}")
    
 
    val numNonZeros = (rows * cols * density).toInt
    val entries = scala.collection.mutable.Set[(Int, Int)]()
    
    while (entries.size < numNonZeros) {
      val row = random.nextInt(rows) + 1  
      val col = random.nextInt(cols) + 1
      entries.add((row, col))
    }
    
    
    entries.toSeq.sorted.foreach { case (row, col) =>
      val value = random.nextDouble() * 10.0  
      writer.println(f"$row $col $value%.6f")
    }
    
    writer.close()
    println(s"Generated sparse matrix: $filename")
  }
 
  def generateDenseMatrix(rows: Int, cols: Int, filename: String): Unit = {
    val random = new Random(42)
    val writer = new PrintWriter(new File(filename))
    
    
    writer.println(s"$rows $cols")
    
     for (i <- 0 until rows) {
      val rowValues = (0 until cols).map(_ => f"${random.nextDouble() * 10.0}%.6f")
      writer.println(rowValues.mkString(" "))
    }
    
    writer.close()
    println(s"Generated dense matrix: $filename")
  }
  
   
  def generateDenseVector(size: Int, filename: String): Unit = {
    val random = new Random(42)
    val writer = new PrintWriter(new File(filename))
    
    
    writer.println(size)
    
 
    for (i <- 0 until size) {
      writer.println(f"${random.nextDouble() * 10.0}%.6f")
    }
    
    writer.close()
    println(s"Generated dense vector: $filename")
  }
  
  
  def generateSparseVector(size: Int, density: Double, filename: String): Unit = {
    val random = new Random(42)
    val writer = new PrintWriter(new File(filename))
    
    val numNonZeros = (size * density).toInt
    
     
    writer.println(s"$size $numNonZeros")
    
 
    val indices = random.shuffle((0 until size).toList).take(numNonZeros).sorted
    
 
    indices.foreach { idx =>
      val value = random.nextDouble() * 10.0
      writer.println(f"$idx $value%.6f")
    }
    
    writer.close()
    println(s"Generated sparse vector: $filename")
  }
  
 
  def createDirectories(): Unit = {
    val dirs = Seq(
      "data/raw-format/small",
      "data/raw-format/large",
      "data/coo/small",
      "data/coo/large",
      "data/csr/small",
      "data/csr/large",
      "data/csc/small",
      "data/csc/large",
      "data/csf/small",
      "data/csf/large",
      "data/sell/small",
      "data/sell/large"
    )
    
    dirs.foreach { dir =>
      new File(dir).mkdirs()
    }
    println("Created directory structure")
  }
  
  def main(args: Array[String]): Unit = {
    println("=== PDSS Data Generator ===")
    
  
    createDirectories()
    
 
    println("\n--- Generating SMALL datasets ---")
    
 
    generateSparseMatrix(
      rows = 10,
      cols = 10,
      density = 0.3,
      filename = "data/raw-format/small/sparse_matrix_small.mtx"
    )
    
 
    generateDenseMatrix(
      rows = 10,
      cols = 10,
      filename = "data/raw-format/small/dense_matrix_small.txt"
    )
    
 
    generateDenseVector(
      size = 10,
      filename = "data/raw-format/small/dense_vector_small.txt"
    )
    
  
    generateSparseVector(
      size = 10,
      density = 0.4,
      filename = "data/raw-format/small/sparse_vector_small.txt"
    )
    
 
 
    generateSparseMatrix(
      rows = 1000,
      cols = 1000,
      density = 0.3,
      filename = "data/raw-format/large/sparse_matrix_large.mtx"
    )
    
   
    generateDenseMatrix(
      rows = 1000,
      cols = 10,
      filename = "data/raw-format/large/dense_matrix_large.txt"
    )
    
 
    generateDenseVector(
      size = 1000,
      filename = "data/raw-format/large/dense_vector_large.txt"
    )
   
    generateSparseVector(
      size = 1000,
      density = 0.3,
      filename = "data/raw-format/large/sparse_vector_large.txt"
    )
    
    println("\n=== Data generation complete! ===")
    println("Files created in data/raw-format/small/ and data/raw-format/large/")
  }
}