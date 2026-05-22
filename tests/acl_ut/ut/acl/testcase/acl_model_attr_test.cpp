#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "acl/acl_mdl.h"
#include "acl_stub.h"

using namespace testing;
using namespace std;

class UTEST_ACL_ModelAttr : public testing::Test {
protected:
    virtual void SetUp() {
        MockFunctionTest::aclStubInstance().ResetToDefaultMock();
    }
    virtual void TearDown() {
        Mock::VerifyAndClear((void *)(&MockFunctionTest::aclStubInstance()));
    }
};

TEST_F(UTEST_ACL_ModelAttr, SetAttrNullModelId)
{
    int32_t priority = 3;
    aclError ret = aclmdlSetAttr(nullptr, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(priority));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, GetAttrNullModelId)
{
    int32_t priority = 0;
    aclError ret = aclmdlGetAttr(nullptr, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(priority));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, SetAttrNullAttrValue)
{
    uint32_t modelId = 100;
    aclError ret = aclmdlSetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, nullptr, sizeof(int32_t));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, GetAttrNullAttrValue)
{
    uint32_t modelId = 100;
    aclError ret = aclmdlGetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, nullptr, sizeof(int32_t));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, SetAttrInvalidValueSize)
{
    uint32_t modelId = 100;
    int32_t priority = 3;
    aclError ret = aclmdlSetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(int64_t));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, GetAttrInvalidValueSize)
{
    uint32_t modelId = 100;
    int32_t priority = 0;
    aclError ret = aclmdlGetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(int64_t));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, SetAttrUnsupportedAttr)
{
    uint32_t modelId = 100;
    int32_t value = 0;
    aclmdlAttr invalidAttr = static_cast<aclmdlAttr>(999);
    aclError ret = aclmdlSetAttr(&modelId, invalidAttr, &value, sizeof(value));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, GetAttrUnsupportedAttr)
{
    uint32_t modelId = 100;
    int32_t value = 0;
    aclmdlAttr invalidAttr = static_cast<aclmdlAttr>(999);
    aclError ret = aclmdlGetAttr(&modelId, invalidAttr, &value, sizeof(value));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, SetAttrPriorityOutOfRangeLow)
{
    uint32_t modelId = 100;
    int32_t priority = -1;
    aclError ret = aclmdlSetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(priority));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, SetAttrPriorityOutOfRangeHigh)
{
    uint32_t modelId = 100;
    int32_t priority = 8;
    aclError ret = aclmdlSetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(priority));
    EXPECT_EQ(ret, ACL_ERROR_INVALID_PARAM);
}

TEST_F(UTEST_ACL_ModelAttr, SetAttrPriorityMinValid)
{
    uint32_t modelId = 100;
    int32_t priority = 0;
    aclError ret = aclmdlSetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(priority));
    // Model not loaded in UT, expect model not found error
    EXPECT_EQ(ret, ACL_ERROR_GE_EXEC_MODEL_ID_INVALID);
}

TEST_F(UTEST_ACL_ModelAttr, SetAttrPriorityMaxValid)
{
    uint32_t modelId = 100;
    int32_t priority = 7;
    aclError ret = aclmdlSetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(priority));
    EXPECT_EQ(ret, ACL_ERROR_GE_EXEC_MODEL_ID_INVALID);
}

TEST_F(UTEST_ACL_ModelAttr, GetAttrPriorityInvalidModelId)
{
    uint32_t modelId = 100;
    int32_t priority = 0;
    aclError ret = aclmdlGetAttr(&modelId, ACL_MDL_ATTR_PRIORITY, &priority, sizeof(priority));
    // Model not loaded in UT, expect model not found error
    EXPECT_EQ(ret, ACL_ERROR_GE_EXEC_MODEL_ID_INVALID);
}
