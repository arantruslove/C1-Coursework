"""Module containing the dual number class

This module contains the implementation dual numbers including some of their 
mathematical operations.

Classes: Dual
"""

import math


# Utility functions for Dual class
def handle_scalars(func):
    """
    Decorator to handle operations between a Dual and a scalar.

    Converts the scalar to a Dual number with a dual part of 0 if necessary.
    """

    def wrapper(self, other):
        if isinstance(other, (int, float)):  # Convert scalar to Dual
            other = Dual(other, 0)
        if not isinstance(other, Dual):  # Ensure the other operand is a Dual
            raise TypeError(f"Unsupported type for operation: {type(other)}")
        return func(self, other)

    return wrapper


# Dual class
class Dual:
    """
    Represents a dual number.

    A dual number is an extension of real numbers used for automatic differentiation
    and other mathematical purposes. It consists of a real part and a dual part.

    Attributes:
        real (float): The real part of the dual number.
        dual (float): The dual part of the dual number.
    """

    def __init__(self, real, dual):
        """
        Initializes the dual number with a real and dual part.

        Args:
            real (float): The real part of the dual number.
            dual (float): The dual part of the dual number.
        """
        if not isinstance(real, (int, float)):
            raise TypeError(f"Unsupported type for dual number: {type(real)}")
        if not isinstance(dual, (int, float)):
            raise TypeError(f"Unsupported type for dual number: {type(dual)}")

        self.real = real
        self.dual = dual

    @handle_scalars
    def __add__(self, other):
        """
        Adds this dual number to another.

        This method is called when the 'Dual' object is the left-hand operand.

        Args:
            other (Dual): The other dual number to add.

        Returns:
            Dual: The sum of the two dual numbers.
        """
        real_part = self.real + other.real
        dual_part = self.dual + other.dual
        return Dual(real_part, dual_part)

    @handle_scalars
    def __radd__(self, other):
        """
        Adds a scalar or dual number to this dual number.

        This method is called when the 'Dual' object is the right-hand operand.

        Args:
            other (Dual): The other dual number to add.

        Returns:
            Dual: The sum of the two dual numbers.
        """
        real_part = self.real + other.real
        dual_part = self.dual + other.dual
        return Dual(real_part, dual_part)

    @handle_scalars
    def __sub__(self, other):
        """
        Subtracts another dual number or scalar from this dual number.

        This method is called when the 'Dual' object is the left-hand operand.

        Args:
            other (Dual): The other dual number to subtract.

        Returns:
            Dual: The difference of the two dual numbers.
        """
        real_part = self.real - other.real
        dual_part = self.dual - other.dual
        return Dual(real_part, dual_part)

    def __neg__(self):
        """
        Negates this dual number.

        Returns:
            Dual: The negated form of the dual number.
        """
        return Dual(-self.real, -self.dual)

    @handle_scalars
    def __rsub__(self, other):
        """
        Subtracts this dual number from another dual number or scalar.

        This method is called when the 'Dual' object is the right-hand operand.

        Args:
            other (Dual): The other dual number to subtract.

        Returns:
            Dual: The difference of the two dual numbers.
        """
        real_part = other.real - self.real
        dual_part = other.dual - self.dual
        return Dual(real_part, dual_part)

    @handle_scalars
    def __mul__(self, other):
        """
        Multiplies this dual number with another dual number or scalar.

        This method is called when the 'Dual' object is the left-hand operand.

        Args:
            other (Dual): The other dual number to multiply.

        Returns:
            Dual: The product of the two dual numbers.
        """
        real_part = self.real * other.real
        dual_part = self.real * other.dual + self.dual * other.real
        return Dual(real_part, dual_part)

    @handle_scalars
    def __rmul__(self, other):
        """
        Multiplies this dual number with another dual number or scalar.

        This method is called when the 'Dual' object is the right-hand operand.

        Args:
            other (Dual): The other dual number to multiply.

        Returns:
            Dual: The product of the two dual numbers.
        """
        real_part = self.real * other.real
        dual_part = self.real * other.dual + self.dual * other.real
        return Dual(real_part, dual_part)

    @handle_scalars
    def __truediv__(self, other):
        """
        Divides this dual number by another dual number or scalar.

        This method is called when the 'Dual' object is the left-hand operand.

        Args:
            other (Dual): The other dual number to divide by.

        Returns:
            Dual: The quotient of the two dual numbers.
        """
        real_part = self.real / other.real
        dual_part = self.dual / other.real - (self.real * other.dual) / other.real**2
        return Dual(real_part, dual_part)

    @handle_scalars
    def __rtruediv__(self, other):
        """
        Divides another dual number or scalar by this dual number.

        This method is called when the 'Dual' object is the left-hand operand.

        Args:
            other (Dual): The other dual number to divide by.

        Returns:
            Dual: The quotient of the two dual numbers.
        """
        real_part = other.real / self.real
        dual_part = other.dual / self.real - (other.real * self.dual) / self.real**2
        return Dual(real_part, dual_part)

    @handle_scalars
    def __pow__(self, other):
        """
        Raises the dual number to a power.

        Args:
            other (float): The power to which the dual number is raised.

        Returns:
            Dual: The dual number raised to the given power.
        """
        real_part = self.real**other.real
        dual_part = self.real**other.real * (
            other.dual * math.log(self.real) + (self.dual * other.real) / self.real
        )
        return Dual(real_part, dual_part)

    @handle_scalars
    def __rpow__(self, other):
        """
        Raises the dual number to a power.

        Args:
            other (float): The power to which the dual number is raised.

        Returns:
            Dual: The dual number raised to the given power.
        """
        real_part = other.real**self.real
        dual_part = other.real**self.real * (
            self.dual * math.log(other.real) + (other.dual * self.real) / other.real
        )
        return Dual(real_part, dual_part)

    def sin(self):
        """
        Calculates the sine of the dual number.

        Returns:
            Dual: The sine of the dual number.
        """
        real_part = math.sin(self.real)
        dual_part = math.cos(self.real) * self.dual
        return Dual(real_part, dual_part)

    def cos(self):
        """
        Calculates the cosine of the dual number.

        Returns:
            Dual: The cosine of the dual number.
        """
        real_part = math.cos(self.real)
        dual_part = -math.sin(self.real) * self.dual
        return Dual(real_part, dual_part)

    def tan(self):
        """
        Calculates the tangent of the dual number.

        Returns:
            Dual: The tangent of the dual number.
        """
        real_part = math.tan(self.real)
        dual_part = 1 + (math.tan(self.real) ** 2) * self.dual
        return Dual(real_part, dual_part)

    def arcsin(self):
        """
        Calculates the inverse sine of the dual number.

        Returns:
            Dual: The inverse sine of the dual number.
        """
        real_part = math.asin(self.real)
        dual_part = self.dual / math.sqrt(1 - self.real**2)
        return Dual(real_part, dual_part)

    def arccos(self):
        """
        Calculates the inverse cosine of the dual number.

        Returns:
            Dual: The inverse cosine of the dual number.
        """
        real_part = math.acos(self.real)
        dual_part = -self.dual / math.sqrt(1 - self.real**2)
        return Dual(real_part, dual_part)

    def arctan(self):
        """
        Calculates the inverse tangent of the dual number.

        Returns:
            Dual: The inverse tangent of the dual number.
        """
        real_part = math.atan(self.real)
        dual_part = self.dual / (1 + self.real**2)
        return Dual(real_part, dual_part)

    def log(self):
        """
        Calculates the natural logarithm of the dual number.

        Returns:
            Dual: The natural logarithm of the dual number.
        """
        real_part = math.log(self.real)
        dual_part = self.dual / self.real
        return Dual(real_part, dual_part)

    def exp(self):
        """
        Calculates the exponential of the dual number.

        Returns:
            Dual: The exponential of the dual number.
        """
        real_part = math.e**self.real
        dual_part = math.e**self.real * self.dual
        return Dual(real_part, dual_part)

    def sinh(self):
        """
        Calculates the hyperbolic sine of the dual number.

        Returns:
            Dual: The hyperbolic sine of the dual number.
        """
        real_part = math.sinh(self.real)
        dual_part = math.cosh(self.real) * self.dual
        return Dual(real_part, dual_part)

    def cosh(self):
        """
        Calculates the hyperbolic cosine of the dual number.

        Returns:
            Dual: The hyperbolic cosine of the dual number.
        """
        real_part = math.cosh(self.real)
        dual_part = math.sinh(self.real) * self.dual
        return Dual(real_part, dual_part)

    def tanh(self):
        """
        Calculates the hyperbolic tangent of the dual number.

        Returns:
            Dual: The hyperbolic tangent of the dual number.
        """
        real_part = math.tanh(self.real)
        dual_part = self.dual / (math.cosh(self.real) ** 2)
        return Dual(real_part, dual_part)

    def __str__(self):
        """
        Returns a string representation of the dual number.

        Returns:
            str: A string in the format "Dual(real=<real>, dual=<dual>)".
        """
        return f"Dual(real={self.real}, dual={self.dual})"
