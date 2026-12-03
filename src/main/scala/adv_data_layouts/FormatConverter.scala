package adv_data_layouts

import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import common.COOEntry

object FormatConverter {
  
   
  def cooToCSR(cooRDD: RDD[COOEntry], numRows: Int, numCols: Int): CSRMatrix = {
    println("Converting COO → CSR...")
    val startTime = System.nanoTime()
    
    val csr = CSRFormat.fromCOO(cooRDD, numRows, numCols)
    
    val elapsed = (System.nanoTime() - startTime) / 1e9
    println(f"Conversion took $elapsed%.4f seconds")
    
    csr
  }
  
  def cooToCSF(cooRDD: RDD[COOEntry], numRows: Int, numCols: Int): CSFMatrix = {
    println("Converting COO → CSF...")
    val startTime = System.nanoTime()
    
    val csf = CSFFormat.fromCOO(cooRDD, numRows, numCols)
    
    val elapsed = (System.nanoTime() - startTime) / 1e9
    println(f"Conversion took $elapsed%.4f seconds")
    
    csf
  }
  
  def csrToCOO(csr: CSRMatrix, sc: SparkContext): RDD[COOEntry] = {
    println("Converting CSR → COO...")
    
    val entries = for {
      row <- 0 until csr.numRows
      idx <- csr.rowPtr(row) until csr.rowPtr(row + 1)
    } yield COOEntry(row, csr.colIdx(idx), csr.values(idx))
    
    sc.parallelize(entries)
  }
  
  def csfToCOO(csf: CSFMatrix, sc: SparkContext): RDD[COOEntry] = {
    println("Converting CSF → COO...")
    
    val entries = for {
      fiberIdx <- csf.fiberRows.indices
      row = csf.fiberRows(fiberIdx)
      colIdx <- csf.fiberCols(fiberIdx).indices
      col = csf.fiberCols(fiberIdx)(colIdx)
      value = csf.fiberValues(fiberIdx)(colIdx)
    } yield COOEntry(row, col, value)
    
    sc.parallelize(entries)
  }
  
  def demonstrateConversions(
    cooRDD: RDD[COOEntry],
    numRows: Int,
    numCols: Int,
    sc: SparkContext
  ): Unit = {
    
    println("\n" + "=" * 60)
    println("FORMAT CONVERSION DEMONSTRATION")
    println("=" * 60)
    
     
    val csr = cooToCSR(cooRDD, numRows, numCols)
    csr.printStats()
    
     
    val csf = cooToCSF(cooRDD, numRows, numCols)
    csf.printStats()
    
    
    val cooFromCSR = csrToCOO(csr, sc)
    println(f"\nCSR → COO: ${cooFromCSR.count()} elements")
    
     
    val cooFromCSF = csfToCOO(csf, sc)
    println(f"CSF → COO: ${cooFromCSF.count()} elements")
    
    println("\n✓ All format conversions completed successfully")
  }
}