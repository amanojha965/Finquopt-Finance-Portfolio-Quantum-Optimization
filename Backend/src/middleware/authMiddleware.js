// JWT authentication middleware
// TODO: Implement JWT token verification

const protect = async (req, res, next) => {
  // TODO: Verify JWT token from Authorization header
  next();
};

module.exports = { protect };
