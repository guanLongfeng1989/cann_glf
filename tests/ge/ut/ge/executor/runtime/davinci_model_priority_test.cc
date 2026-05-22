#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "graph/load/model_manager/davinci_model.h"
#include "graph/model.h"

using namespace testing;
using namespace ge;

class UTEST_DavinciModel_StreamPriority : public testing::Test {
protected:
    virtual void SetUp() {
    }
    virtual void TearDown() {
    }
};

TEST_F(UTEST_DavinciModel_StreamPriority, CollectOwnedStreamsEmpty)
{
    DavinciModel model(0, nullptr);
    std::vector<aclrtStream> streams;
    model.CollectOwnedStreams(streams);
    EXPECT_TRUE(streams.empty());
}

TEST_F(UTEST_DavinciModel_StreamPriority, GetStreamPriorityDefault)
{
    DavinciModel model(0, nullptr);
    int32_t priority = -1;
    Status ret = model.GetStreamPriority(priority);
    EXPECT_EQ(ret, SUCCESS);
    EXPECT_EQ(priority, 0);
}

TEST_F(UTEST_DavinciModel_StreamPriority, SetStreamPriorityNoStreams)
{
    DavinciModel model(0, nullptr);
    Status ret = model.SetStreamPriority(5);
    EXPECT_EQ(ret, SUCCESS);
}

TEST_F(UTEST_DavinciModel_StreamPriority, SetAndGetStreamPriority)
{
    DavinciModel model(0, nullptr);
    Status ret = model.SetStreamPriority(3);
    EXPECT_EQ(ret, SUCCESS);

    int32_t priority = -1;
    ret = model.GetStreamPriority(priority);
    EXPECT_EQ(ret, SUCCESS);
    EXPECT_EQ(priority, 3);
}

TEST_F(UTEST_DavinciModel_StreamPriority, SetStreamPriorityMultipleUpdates)
{
    DavinciModel model(0, nullptr);
    EXPECT_EQ(model.SetStreamPriority(2), SUCCESS);
    EXPECT_EQ(model.SetStreamPriority(5), SUCCESS);
    EXPECT_EQ(model.SetStreamPriority(7), SUCCESS);

    int32_t priority = -1;
    EXPECT_EQ(model.GetStreamPriority(priority), SUCCESS);
    EXPECT_EQ(priority, 7);
}

TEST_F(UTEST_DavinciModel_StreamPriority, GetStreamPriorityConst)
{
    DavinciModel model(0, nullptr);
    model.SetStreamPriority(4);

    int32_t priority = -1;
    Status ret = model.GetStreamPriority(priority);
    EXPECT_EQ(ret, SUCCESS);
    EXPECT_EQ(priority, 4);
}
