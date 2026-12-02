import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD
import java.io.PrintWriter
import java.io.File

object DataLayoutConverter {
  
  
  case class COOEntry(row: Int, col: Int, value: Double)
  case class CSRMatrix(rowPtr: Array[Int], colIdx: Array[Int], values: Array[Double], numRows: Int, numCols: Int)
  case class CSCMatrix(colPtr: Array[Int], rowIdx: Array[Int], values: Array[Double], numRows: Int, numCols: Int)
  
 
  def loadMatrixMarket(sc: SparkContext, filename: String): (RDD[COOEntry], Int, Int) = {
    val lines = sc.textFile(filename)
    
    
    val header = lines.filter(line => !line.startsWith("%")).first()
    val dims = header.split("\\s+")
    val numRows = dims(0).toInt
    val numCols = dims(1).toInt
      
    val data = lines
      .filter(line => !line.startsWith("%"))
      .zipWithIndex()
      .filter { case (_, idx) => idx > 0 }  
      .map { case (line, _) =>
        val parts = line.trim.split("\\s+")
        COOEntry(
          row = parts(0).toInt - 1,  
          col = parts(1).toInt - 1,
          value = parts(2).toDouble
        )
      }
    
    (data, numRows, numCols)
  }
  
  
  def saveCOO(data: RDD[COOEntry], numRows: Int, numCols: Int, filename: String): Unit = {
    val writer = new PrintWriter(new File(filename))
    
    
    writer.println(s"# COO Format")
    writer.println(s"# Rows: $numRows, Cols: $numCols")
    writer.println(s"$numRows $numCols ${data.count()}")
    
 
    data.collect().sortBy(e => (e.row, e.col)).foreach { entry =>
      writer.println(f"${entry.row} ${entry.col} ${entry.value}%.6f")
    }
    
    writer.close()
    println(s"Saved COO format: $filename")
  }
 
  def cooToCSR(cooData: RDD[COOEntry], numRows: Int, numCols: Int): CSRMatrix = {
    val sorted = cooData.collect().sortBy(e => (e.row, e.col))
    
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
  
  
  def saveCSR(csr: CSRMatrix, filename: String): Unit = {
    val writer = new PrintWriter(new File(filename))
    
    writer.println(s"# CSR Format")
    writer.println(s"# Rows: ${csr.numRows}, Cols: ${csr.numCols}")
    writer.println(s"${csr.numRows} ${csr.numCols} ${csr.values.length}")
    
     
    writer.println("# Row Pointers")
    writer.println(csr.rowPtr.mkString(" "))
    
    
    writer.println("# Column Indices")
    writer.println(csr.colIdx.mkString(" "))
   
    writer.println("# Values")
    writer.println(csr.values.map(v => f"$v%.6f").mkString(" "))
    
    writer.close()
    println(s"Saved CSR format: $filename")
  }
  
   
  def cooToCSC(cooData: RDD[COOEntry], numRows: Int, numCols: Int): CSCMatrix = {
    val sorted = cooData.collect().sortBy(e => (e.col, e.row))
    
    val colPtr = new Array[Int](numCols + 1)
    val rowIdx = sorted.map(_.row)
    val values = sorted.map(_.value)
    
    
    var currentCol = 0
    sorted.zipWithIndex.foreach { case (entry, idx) =>
      while (currentCol < entry.col) {
        currentCol += 1
        colPtr(currentCol) = idx
      }
    }
    
 
    while (currentCol < numCols) {
      currentCol += 1
      colPtr(currentCol) = sorted.length
    }
    
    CSCMatrix(colPtr, rowIdx, values, numRows, numCols)
  }
  
   
  def saveCSC(csc: CSCMatrix, filename: String): Unit = {
    val writer = new PrintWriter(new File(filename))
    
    writer.println(s"# CSC Format")
    writer.println(s"# Rows: ${csc.numRows}, Cols: ${csc.numCols}")
    writer.println(s"${csc.numRows} ${csc.numCols} ${csc.values.length}")
    
    
    writer.println("# Column Pointers")
    writer.println(csc.colPtr.mkString(" "))
    
 
    writer.println("# Row Indices")
    writer.println(csc.rowIdx.mkString(" "))
    
 
    writer.println("# Values")
    writer.println(csc.values.map(v => f"$v%.6f").mkString(" "))
    
    writer.close()
    println(s"Saved CSC format: $filename")
  }
  
 
  def saveCSF(cooData: RDD[COOEntry], numRows: Int, numCols: Int, filename: String): Unit = {
    val writer = new PrintWriter(new File(filename))
    
    writer.println(s"# CSF Format (2D)")
    writer.println(s"# Rows: $numRows, Cols: $numCols")
    
  
    val byRow = cooData.collect().groupBy(_.row).toSeq.sortBy(_._1)
    
    writer.println(s"# Number of non-empty rows: ${byRow.length}")
    
    byRow.foreach { case (row, entries) =>
      val sorted = entries.sortBy(_.col)
      writer.println(s"Row $row: ${sorted.length} entries")
      sorted.foreach { entry =>
        writer.println(f"  ${entry.col} ${entry.value}%.6f")
      }
    }
    
    writer.close()
    println(s"Saved CSF format: $filename")
  }
  
   
  def saveELLPACK(cooData: RDD[COOEntry], numRows: Int, numCols: Int, filename: String): Unit = {
    val writer = new PrintWriter(new File(filename))
    
    writer.println(s"# SELL/ELLPACK Format")
    writer.println(s"# Rows: $numRows, Cols: $numCols")
    
 
    val byRow = cooData.collect().groupBy(_.row)
    val maxElementsPerRow = if (byRow.nonEmpty) byRow.values.map(_.length).max else 0
    
    writer.println(s"# Max elements per row: $maxElementsPerRow")
    writer.println(s"$numRows $numCols $maxElementsPerRow")
    
     for (row <- 0 until numRows) {
      val entries = byRow.getOrElse(row, Array()).sortBy(_.col)
      val colIndices = entries.map(_.col) ++ Array.fill(maxElementsPerRow - entries.length)(-1)
      val values = entries.map(_.value) ++ Array.fill(maxElementsPerRow - entries.length)(0.0)
      
      writer.println(s"Row $row:")
      writer.println(s"  Cols: ${colIndices.mkString(" ")}")
      writer.println(s"  Vals: ${values.map(v => f"$v%.6f").mkString(" ")}")
    }
    
    writer.close()
    println(s"Saved ELLPACK format: $filename")
  }
  
  
  def convertAllFormats(sc: SparkContext, size: String): Unit = {
    println(s"\n=== Converting $size dataset ===")
    
    val inputFile = s"data/raw-format/$size/sparse_matrix_$size.mtx"
  
    val (cooData, numRows, numCols) = loadMatrixMarket(sc, inputFile)
  
    saveCOO(cooData, numRows, numCols, s"data/coo/$size/matrix_coo.txt")
 
    val csr = cooToCSR(cooData, numRows, numCols)
    saveCSR(csr, s"data/csr/$size/matrix_csr.txt")
  
    val csc = cooToCSC(cooData, numRows, numCols)
    saveCSC(csc, s"data/csc/$size/matrix_csc.txt")
    
 
    saveCSF(cooData, numRows, numCols, s"data/csf/$size/matrix_csf.txt")
    
 
    saveELLPACK(cooData, numRows, numCols, s"data/sell/$size/matrix_sell.txt")
    
    println(s"Completed conversion for $size dataset")
  }
  
  def main(args: Array[String]): Unit = {
    println("=== PDSS Data Layout Converter ===")
    
 
    val conf = new SparkConf()
      .setAppName("DataLayoutConverter")
      .setMaster("local[*]")
    
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    
    try {
 
      convertAllFormats(sc, "small")
       
      convertAllFormats(sc, "large")
      
     
    } finally {
      sc.stop()
    }
  }
}