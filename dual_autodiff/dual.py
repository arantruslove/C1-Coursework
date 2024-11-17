import numpy as np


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
        self.real = real
        self.dual = dual

    def __add__(self, other):
        """
        Adds this dual number to another.

        Args:
            other (Dual): The other dual number to add.

        Returns:
            Dual: The sum of the two dual numbers.
        """
        real_part = self.real + other.real
        dual_part = self.dual + other.dual
        return Dual(real_part, dual_part)

    def __sub__(self, other):
        """
        Subtracts this dual number from another.

        Args:
            other (Dual): The other dual number to subtract.

        Returns:
            Dual: The difference of the two dual numbers.
        """
        real_part = self.real - other.real
        dual_part = self.dual - other.dual
        return Dual(real_part, dual_part)

    def __mul__(self, other):
        """
        Multiplies this dual number with another.

        Args:
            other (Dual): The other dual number to multiply.

        Returns:
            Dual: The product of the two dual numbers.
        """
        real_part = self.real * other.real
        dual_part = self.real * other.dual + self.dual * other.real
        return Dual(real_part, dual_part)

    def __truediv__(self, other):
        """
        Divides this dual number by another.

        Args:
            other (Dual): The other dual number to divide by.

        Returns:
            Dual: The quotient of the two dual numbers.
        """
        real_part = self.real / other.real
        dual_part = self.dual / other.real - (self.real * other.dual) / other.real**2
        return Dual(real_part, dual_part)

    def __pow__(self, exponent):
        """
        Raises the dual number to a power.

        Args:
            exponent (float): The power to which the dual number is raised.

        Returns:
            Dual: The dual number raised to the given power.
        """
        real_part = self.real**exponent
        dual_part = exponent * self.real ** (exponent - 1) * self.dual
        return Dual(real_part, dual_part)

    def sin(self):
        """
        Calculates the sine of the dual number.

        Returns:
            Dual: The sine of the dual number.
        """
        real_part = np.sin(self.real)
        dual_part = np.cos(self.real) * self.dual
        return Dual(real_part, dual_part)

    def cos(self):
        """
        Calculates the cosine of the dual number.

        Returns:
            Dual: The cosine of the dual number.
        """
        real_part = np.cos(self.real)
        dual_part = -np.sin(self.real) * self.dual
        return Dual(real_part, dual_part)

    def tan(self):
        """
        Calculates the tangent of the dual number.

        Returns:
            Dual: The tangent of the dual number.
        """
        real_part = np.tan(self.real)
        dual_part = 1 + (np.tan(self.real) ** 2) * self.dual
        return Dual(real_part, dual_part)

    def log(self):
        """
        Calculates the natural logarithm of the dual number.

        Returns:
            Dual: The natural logarithm of the dual number.
        """
        real_part = np.log(self.real)
        dual_part = self.dual / self.real
        return Dual(real_part, dual_part)

    def exp(self):
        """
        Calculates the exponential of the dual number.

        Returns:
            Dual: The exponential of the dual number.
        """
        real_part = np.e**self.real
        dual_part = np.e**self.real * self.dual
        return Dual(real_part, dual_part)

    def __str__(self):
        """
        Returns a string representation of the dual number.

        Returns:
            str: A string in the format "Dual(real=<real>, dual=<dual>)".
        """
        return f"Dual(real={self.real}, dual={self.dual})"
