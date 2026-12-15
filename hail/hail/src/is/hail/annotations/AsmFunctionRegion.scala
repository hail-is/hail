package is.hail.asm4s

import is.hail.annotations.Region

trait AsmFunction1RegionUnit {
  def apply(r: Region): Unit
}

trait AsmFunction1RegionLong {
  def apply(r: Region): Long
}

trait AsmFunction2RegionLongUnit {
  def apply(r: Region, a: Long): Unit
}

trait AsmFunction2RegionLongInt {
  def apply(r: Region, a: Long): Int
}

trait AsmFunction2RegionLongLong {
  def apply(r: Region, a: Long): Long
}

trait AsmFunction3RegionLongBooleanLong {
  def apply(r: Region, a: Long, b: Boolean): Long
}

trait AsmFunction3RegionLongLongUnit {
  def apply(r: Region, a: Long, b: Long): Unit
}

trait AsmFunction3RegionLongLongBoolean {
  def apply(r: Region, a: Long, b: Long): Boolean
}

trait AsmFunction3RegionLongIntLong {
  def apply(r: Region, a: Long, b: Int): Long
}

trait AsmFunction3RegionLongLongLong {
  def apply(r: Region, a: Long, b: Long): Long
}

trait AsmFunction4RegionLongRegionLongLong {
  def apply(r1: Region, a: Long, r2: Region, b: Long): Long
}

trait AsmFunction3RegionIteratorJLongBooleanLong {
  def apply(r: Region, a: Iterator[java.lang.Long], b: Boolean): Long
}

trait AsmFunction3RegionLongIteratorJLongBoolean {
  def apply(r: Region, a: Long, b: Iterator[java.lang.Long]): Boolean
}
