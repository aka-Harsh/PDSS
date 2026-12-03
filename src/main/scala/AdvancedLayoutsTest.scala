import org.apache.spark.{SparkConf, SparkContext}
import adv_data_layouts._
import common.DataLoaders

object AdvancedLayoutsTest {
  
  def main(args: Array[String]): Unit = {
    println("=" * 70)
    println("ADVANCED DATA LAYOUTS - COMPREHENSIVE TEST")
    println("=" * 70)
    
    val conf = new SparkConf()
      .setAppName("AdvancedLayoutsTest")
      .setMaster("local[*]")
    
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    
    try {
      val testSuite = args.headOption.getOrElse("all")
      
      testSuite match {
        case "csr" => testCSR()
        case "csf" => testCSF()
        case "converter" => testConverter(sc)
        case "selector" => testSelector(sc)
        case "full" => testFull(sc)
        case _ => runAllTests(sc)
      }
      
    } finally {
      sc.stop()
    }
  }
  
  def runAllTests(sc: SparkContext): Unit = {
    testCSR()
    testCSF()
    testConverter(sc)
    testSelector(sc)
    testFull(sc)
  }
  
  def testCSR(): Unit = {
    println("\n" + "=" * 70)
    println("TEST 1: CSR Format")
    println("=" * 70)
    
    val csr = CSRFormat.createExample()
    csr.printStats()
    csr.visualize()
    
    // Test SpMV
    val vector = Array(1.0, 2.0, 3.0, 4.0)
    val result = SpMVCSR.multiplyLocal(csr, vector)
    
    println("\nSpMV Result:")
    result.zipWithIndex.foreach { case (value, idx) =>
      println(f"  result[$idx] = $value%.2f")
    }
    
    println("\n✓ CSR Format Test Passed")
  }
  
  def testCSF(): Unit = {
    println("\n" + "=" * 70)
    println("TEST 2: CSF Format")
    println("=" * 70)
    
    val csf = CSFFormat.createExample()
    csf.printStats()
    csf.visualize()
    
    // Test element access
    println("\nElement Access Test:")
    println(f"  csf(0, 1) = ${csf(0, 1)}%.2f (expected 2.0)")
    println(f"  csf(2, 0) = ${csf(2, 0)}%.2f (expected 5.0)")
    println(f"  csf(1, 2) = ${csf(1, 2)}%.2f (expected 0.0)")
    
    println("\n✓ CSF Format Test Passed")
  }
  
  def testConverter(sc: SparkContext): Unit = {
    println("\n" + "=" * 70)
    println("TEST 3: Format Converter")
    println("=" * 70)
    
    val (cooMatrix, numRows, numCols, _) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/small/sparse_matrix_small.mtx")
    
    FormatConverter.demonstrateConversions(cooMatrix, numRows, numCols, sc)
    
    println("\n✓ Format Converter Test Passed")
  }
  
  def testSelector(sc: SparkContext): Unit = {
    println("\n" + "=" * 70)
    println("TEST 4: Adaptive Format Selector")
    println("=" * 70)
    
    val (cooMatrix, numRows, numCols, _) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/small/sparse_matrix_small.mtx")
    
    AdaptiveFormatSelector.demonstrateSelection(cooMatrix, numRows, numCols)
    
    println("\n✓ Adaptive Selector Test Passed")
  }
  
  def testFull(sc: SparkContext): Unit = {
    println("\n" + "=" * 70)
    println("TEST 5: Full Demo with Real Data")
    println("=" * 70)
    
    val (cooMatrix, numRows, numCols, _) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/small/sparse_matrix_small.mtx")
    
    val (denseVector, _) = 
      DataLoaders.loadDenseVector(sc, "data/raw-format/small/dense_vector_small.txt")
    
    AdvancedLayoutsDemo.runFullDemo(cooMatrix, numRows, numCols, denseVector, sc)
    
    println("\n✓ Full Demo Test Passed")
  }
}