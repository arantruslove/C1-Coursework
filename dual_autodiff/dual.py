import numpy as np

class Dual:
    def __init__(self, real, dual):
        # Initialise the dual number with a real and dual part
        self.real = real
        self.dual = dual

    def __add__(self, other):
        # Adds this dual number to another
        real_part = self.real + other.real
        dual_part = self.dual + other.dual
        return Dual(real_part, dual_part)
    
    def __sub__(self, other):
        # Subtracts this dual number from another
        real_part = self.real - other.real
        dual_part = self.dual - other.dual
        return Dual(real_part, dual_part)
    
    def __mul__(self, other):
        # Multiplies this dual number with another
        real_part = self.real * other.real
        dual_part = self.real * other.dual + self.dual * other.real
        return Dual(real_part, dual_part)
    
    def __div__(self, other):
        # Divides this dual number by another
        real_part = self.real/other.real
        dual_part = self.dual/other.real - (self.real * other.dual)/other.real**2
        return Dual(real_part, dual_part)
    
    def __pow__(self, exponent):
        # Raises the dual number to a power
        # Should rewrite this to be able to handle dual exponents
        real_part = self.real**exponent
        dual_part = exponent*self.real**(exponent-1)*self.dual
        return Dual(real_part, dual_part)
    
    def sin(self):
        # Returns the sine of the dual number
        real_part = np.sin(self.real)
        dual_part = np.cos(self.real)*self.dual
        return Dual(real_part, dual_part)
    
    def cos(self):
        # Returns the cosine of the dual number
        real_part = np.cos(self.real)
        dual_part = -np.sin(self.real)*self.dual
        return Dual(real_part, dual_part)
    
    def tan(self):
        # Returns tangent of the dual number
        real_part = np.tan(self.real)
        dual_part = 1 + (np.tan(self.real)**2)*self.dual
        return Dual(real_part, dual_part)
    
    def log(self):
        # Returns the natural logarithm of the dual number
        real_part = np.log(self.real)
        dual_part = self.dual/self.real
        return Dual(real_part, dual_part)
    
    def exp(self):
        # Returns the e raised to the power of the dual number
        real_part = np.e**self.real
        dual_part = np.e**self.real*self.dual
        return Dual(real_part, dual_part)
    
    def __str__(self):
        return f"Dual(real={self.real}, dual={self.dual})"
